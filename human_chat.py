"""
Batch Human-Machine Chat Test
Sequentially read JSON files in the output9 directory, chat for 5 rounds each, and automatically switch to the next one
"""

import json
import os
import sys
import threading
import time as time_module
from datetime import datetime
from tkinter import *
from tkinter import scrolledtext, ttk, messagebox

import requests

CONFIG_PATH = "config.json"
PROMPT_TEMPLATE_PATH = "Stephanie2_prompt"
SUMMARY_PROMPT_PATH = "summary_prompt"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

# Input directory
INPUT_DIR = "./"
# Output directory
OUTPUT_BASE_DIR = "history_records"

CONFIG = None


def load_config():
    global CONFIG
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        CONFIG = json.load(f)
    active_api = CONFIG.get("active_api", "school")
    apis = CONFIG.get("apis", {})
    if active_api in apis:
        CONFIG["api"] = apis[active_api]
        print(f"Using API: {active_api}")
    else:
        raise ValueError(f"API configuration not found: {active_api}")


def load_conversation(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_conversation(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_prompt_template(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def parse_timestamp(ts: str):
    ts = ts.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def logical_timestamp(now: datetime, last_history_dt, last_real_time):
    if last_history_dt is not None and last_real_time is not None:
        delta = now - last_real_time
        return last_history_dt + delta
    return now


def build_filled_prompt(template: str, conv_data: dict, memory_summary: str = "") -> str:
    characters = conv_data.get("characters", [])
    name1, name2 = None, None
    name1_personality, name2_personality = "", ""

    for ch in characters:
        if "name1" in ch:
            name1 = ch["name1"]
            name1_personality = ch.get("personality", "")
        if "name2" in ch:
            name2 = ch["name2"]
            name2_personality = ch.get("personality", "")

    user_name = name1 or "User"
    model_name = name2 or "Assistant"
    topic = conv_data.get("topic", "")

    all_conversations = conv_data.get("recent_conversations", [])
    
    history_list = []
    for item in all_conversations:
        history_list.append({
            "timestamp": item.get("timestamp", ""),
            "role": item.get("role", ""),
            "content": item.get("content", "")
        })
    history_text = json.dumps(history_list, ensure_ascii=False, indent=2)
    
    # Extract the last few messages from the same person
    last_name = ""
    last_messages_list = []
    if all_conversations:
        last_name = all_conversations[-1].get("role", "")
        for msg in reversed(all_conversations):
            if msg.get("role") == last_name:
                last_messages_list.insert(0, {
                    "timestamp": msg.get("timestamp", ""),
                    "role": msg.get("role", ""),
                    "content": msg.get("content", "")
                })
            else:
                break
    
    last_messages_text = json.dumps(last_messages_list, ensure_ascii=False, indent=2)
    
    if memory_summary:
        history_text = f"[Previous conversation summary]\n{memory_summary}\n\n[Recent conversations]\n{history_text}"

    filled = template
    filled = filled.replace("<|NAME1|>", user_name)
    filled = filled.replace("<|NAME2|>", model_name)
    filled = filled.replace("<|PERSONALITY1|>", name1_personality)
    filled = filled.replace("<|PERSONALITY2|>", name2_personality)
    filled = filled.replace("<|TOPIC|>", topic)
    filled = filled.replace("<|LAST_NAME|>", last_name)
    filled = filled.replace("<|LAST_MESSAGES|>", last_messages_text)
    filled = filled.replace("<|NAME|>", model_name)
    filled = filled.replace("<|PERSONALITY|>", name2_personality)
    filled = filled.replace("<|HISTORY|>", history_text)
    filled = filled.replace("<|TIME|>", datetime.now().strftime(TIME_FORMAT))
    return filled


def call_model(system_prompt: str) -> tuple:
    api_config = CONFIG.get("api", {})
    base_url = api_config.get("base_url")
    model = api_config.get("model")
    api_key = api_config.get("api_key")
    temperature = api_config.get("temperature", 0.7)
    timeout = api_config.get("timeout", 60)
    concat_think = api_config.get("concat_think", True)
    
    print("\n" + "="*60)
    print("[LLM 调用] 时间:", datetime.now().strftime("%H:%M:%S"))
    print("="*60)
    print("[System Prompt]:")
    print(system_prompt)
    print("="*60)
    
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}],
        "temperature": temperature,
    }

    start_time = time_module.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    elapsed_time = time_module.time() - start_time
    
    data = resp.json()
    choice = data.get("choices", [{}])[0]
    message = choice.get("message", {})
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""

    if concat_think:
        parts = []
        if reasoning.strip():
            parts.append(f"꽁 {reasoning.strip()} <\\think>")
        if content.strip():
            parts.append(content.strip())
        combined = "\n".join(parts).strip() if parts else content
    else:
        combined = content.strip()
    
    print("[LLM 输出]:")
    print(combined)
    print("="*60 + "\n")
    
    return combined, elapsed_time


def extract_response_parts(raw: str):
    TAGS = [
        "꽁", "꽁", "<\\think>",
        "<response>", "</response>", "<\\response>",
        "<wait>", "</wait>", "<\\wait>",
    ]

    def next_tag_index(text: str, start: int):
        min_idx = None
        for t in TAGS:
            idx = text.find(t, start)
            if idx != -1 and (min_idx is None or idx < min_idx):
                min_idx = idx
        return min_idx

    reasoning = None
    think_start = raw.find("꽁")
    if think_start != -1:
        content_start = think_start + len("꽁")
        nt = next_tag_index(raw, content_start)
        if nt is None:
            reasoning = raw[content_start:].strip()
        else:
            reasoning = raw[content_start:nt].strip()

    response_text = None
    resp_start = raw.find("<response>")
    if resp_start != -1:
        content_start = resp_start + len("<response>")
        nt = next_tag_index(raw, content_start)
        if nt is None:
            response_text = raw[content_start:].strip()
        else:
            response_text = raw[content_start:nt].strip()

    has_wait = any(tag in raw for tag in ["<wait>", "</wait>", "<\\wait>"])
    is_wait = bool(has_wait and not response_text)

    return reasoning, response_text, is_wait


def get_all_json_files(input_dir: str) -> list:
    """Get all JSON files, support three-level directory structure: output9_turn/output9-X/Topic/xxx.json"""
    json_files = []
    for turn_folder in sorted(os.listdir(input_dir)):
        turn_path = os.path.join(input_dir, turn_folder)
        if os.path.isdir(turn_path):
            for topic_folder in sorted(os.listdir(turn_path)):
                topic_path = os.path.join(turn_path, topic_folder)
                if os.path.isdir(topic_path):
                    for filename in sorted(os.listdir(topic_path)):
                        if filename.endswith(".json"):
                            json_files.append({
                                "turn": turn_folder,
                                "topic": topic_folder,
                                "filename": filename,
                                "path": os.path.join(topic_path, filename)
                            })
    return json_files


def count_turns_in_file(filepath: str, user_name: str) -> int:
    """Count the number of rounds in the file"""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        conversations = data.get("recent_conversations", [])
        turns = 0
        prev_was_user = False
        for msg in conversations:
            is_user = msg.get("role") == user_name
            if is_user and not prev_was_user:
                turns += 1
            prev_was_user = is_user
        return turns
    except Exception:
        return 0


def find_resume_index(json_files: list, output_dir: str, target_turns: int) -> int:
    """Find the index to resume"""
    for i, file_info in enumerate(json_files):
        output_path = os.path.join(output_dir, file_info["turn"], file_info["topic"], file_info["filename"])
        if not os.path.exists(output_path):
            return i
        # Check if already completed
        # Need to get user_name first
        try:
            with open(file_info["path"], "r", encoding="utf-8") as f:
                orig_data = json.load(f)
            chars = orig_data.get("characters", [])
            user_name = None
            for ch in chars:
                if "name1" in ch:
                    user_name = ch["name1"]
                    break
            if user_name:
                completed_turns = count_turns_in_file(output_path, user_name)
                if completed_turns < target_turns:
                    return i
        except Exception:
            return i
    return len(json_files)  # All complete


def generate_html(conv_data: dict, output_path: str):
    """Generate visual HTML"""
    characters = conv_data.get("characters", [])
    name1, name2 = "User", "Assistant"
    for ch in characters:
        if "name1" in ch:
            name1 = ch["name1"]
        if "name2" in ch:
            name2 = ch["name2"]
    
    topic = conv_data.get("topic", "")
    conversations = conv_data.get("recent_conversations", [])
    
    html = f'''<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>{topic}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 600px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
.header {{ background: #075e54; color: white; padding: 15px; border-radius: 10px 10px 0 0; margin-bottom: 10px; }}
.chat {{ background: white; border-radius: 0 0 10px 10px; padding: 15px; }}
.msg {{ margin: 10px 0; padding: 10px 15px; border-radius: 10px; max-width: 80%; }}
.msg.left {{ background: #fff; border: 1px solid #e0e0e0; margin-right: auto; }}
.msg.right {{ background: #dcf8c6; margin-left: auto; }}
.name {{ font-size: 12px; color: #666; margin-bottom: 3px; }}
.time {{ font-size: 10px; color: #999; text-align: right; }}
</style></head><body>
<div class="header"><h3>{topic}</h3><small>{name1} & {name2}</small></div>
<div class="chat">'''
    
    for msg in conversations:
        role = msg.get("role", "")
        content = msg.get("content", "").replace("<", "&lt;").replace(">", "&gt;")
        timestamp = msg.get("timestamp", "")
        time_str = timestamp.split(" ")[-1] if timestamp else ""
        
        side = "right" if role == name1 else "left"
        html += f'<div class="msg {side}"><div class="name">{role}</div>{content}<div class="time">{time_str}</div></div>'
    
    html += '</div></body></html>'
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


class BatchHumanChatApp:
    def __init__(self, root, turns_per_conv=5):
        self.root = root
        self.root.title("Chat Conversations with Stephanie2")  # Updated title
        self.root.geometry("1100x750")
        self.root.resizable(False, False)

        self.turns_per_conv = turns_per_conv
        self.current_turn = 0  # Number of completed chat rounds

        # Load configuration
        load_config()
        self.template = load_prompt_template(PROMPT_TEMPLATE_PATH)

        # Get all JSON files
        self.json_files = get_all_json_files(INPUT_DIR)
        self.total_files = len(self.json_files)

        # Create output directory
        os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

        # Resume from breakpoint: find the position to continue
        self.current_index = find_resume_index(self.json_files, OUTPUT_BASE_DIR, turns_per_conv)
        if self.current_index > 0:
            print(f"[Resume] Skipping {self.current_index} completed chats, continuing from the {self.current_index + 1}th")

        # Current conversation data
        self.conv_data = None
        self.user_name = None
        self.model_name = None
        self.output_path = None
        self.html_path = None

        # Time tracking
        self.last_history_dt = None
        self.last_real_time = None

        # Thread control
        self.model_thread = None
        self.model_stop_event = None

        self.setup_ui()

        # Load conversation (start from the breakpoint)
        if self.json_files and self.current_index < self.total_files:
            self.load_conversation_at_index(self.current_index)

    def setup_ui(self):
        main_frame = Frame(self.root)
        main_frame.pack(padx=10, pady=10, fill=BOTH, expand=True)

        # Unified font size
        unified_font = ("Microsoft YaHei UI", 12)

        # Top - Progress and Control
        top_frame = Frame(main_frame)
        top_frame.pack(fill=X, pady=(0, 10))

        self.progress_label = Label(top_frame, text="Progress: 0/0", font=unified_font)
        self.progress_label.pack(side=LEFT)

        self.topic_label = Label(top_frame, text="Topic: -", font=unified_font, fg="#1976d2")
        self.topic_label.pack(side=LEFT, padx=(20, 0))

        self.turn_label = Label(top_frame, text="Rounds: 0/5", font=unified_font, fg="#2e7d32")
        self.turn_label.pack(side=LEFT, padx=(20, 0))

        # Skip button
        self.skip_button = ttk.Button(top_frame, text="Skip Current", command=self.skip_current)
        self.skip_button.pack(side=RIGHT, padx=(5, 0))

        # Left - Chat Display Area
        left_frame = Frame(main_frame, width=750)
        left_frame.pack(side=LEFT, fill=BOTH, expand=True)
        left_frame.pack_propagate(False)

        self.chat_display = scrolledtext.ScrolledText(
            left_frame, wrap=WORD, state=DISABLED,
            font=unified_font, bg="#f5f5f5"
        )
        self.chat_display.pack(fill=BOTH, expand=True)

        # Input Area
        input_frame = Frame(left_frame)
        input_frame.pack(fill=X, pady=(5, 0))

        self.send_button = ttk.Button(input_frame, text="Send", command=self.send_message)
        self.send_button.pack(side=RIGHT, padx=(5, 0))

        self.input_field = Text(input_frame, height=3, font=unified_font)
        self.input_field.pack(side=LEFT, fill=BOTH, expand=True)
        self.input_field.bind("<Return>", self.on_enter)

        # Message Styles
        self.msg_margin = 350
        self.chat_display.tag_config("user_name", foreground="#2e7d32", font=("Microsoft YaHei UI", 12, "bold"),
                                     justify="left", lmargin1=self.msg_margin, lmargin2=self.msg_margin)
        self.chat_display.tag_config("user_time", foreground="#888888", font=unified_font,
                                     justify="left", lmargin1=self.msg_margin, lmargin2=self.msg_margin)
        self.chat_display.tag_config("user_msg", foreground="#2e7d32", font=unified_font,
                                     justify="left", lmargin1=self.msg_margin, lmargin2=self.msg_margin)
        self.chat_display.tag_config("model_name", foreground="#1976d2", font=("Microsoft YaHei UI", 12, "bold"))
        self.chat_display.tag_config("model_time", foreground="#888888", font=unified_font)
        self.chat_display.tag_config("model_msg", foreground="#1976d2", font=unified_font,
                                     rmargin=self.msg_margin)
        self.chat_display.tag_config("system", foreground="#f57c00", font=("Microsoft YaHei UI", 12, "italic"),
                                     justify="center")

        # Right - System Information
        right_frame = Frame(main_frame, width=300)
        right_frame.pack(side=RIGHT, fill=BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)

        Label(right_frame, text="System Information", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor=W)
        self.meta_display = scrolledtext.ScrolledText(
            right_frame, wrap=WORD, state=DISABLED,
            font=unified_font, bg="#fff3e0"
        )
        self.meta_display.pack(fill=BOTH, expand=True)
        self.meta_display.tag_config("meta", foreground="#f57c00")
        self.meta_display.tag_config("time", foreground="#757575", font=unified_font)

        Label(right_frame, text="Character Information", font=("Microsoft YaHei UI", 12, "bold")).pack(anchor=W, pady=(10, 0))
        self.persona_display = scrolledtext.ScrolledText(
            right_frame, wrap=WORD, state=DISABLED,
            font=unified_font, bg="#e3f2fd"
        )
        self.persona_display.pack(fill=BOTH, expand=True)
        self.persona_display.tag_config("persona", foreground="#1565c0")

    def load_conversation_at_index(self, index):
        """Load a specific conversation"""
        # Stop previous model thread
        if self.model_thread and self.model_thread.is_alive():
            if self.model_stop_event:
                self.model_stop_event.set()
            self.model_thread.join(timeout=2)
        
        if index >= self.total_files:
            self.append_system_message("All conversations completed!")
            self.send_button.config(state=DISABLED)
            return
        
        self.current_index = index
        self.current_turn = 0
        
        file_info = self.json_files[index]
        turn = file_info["turn"]
        topic = file_info["topic"]
        filename = file_info["filename"]
        filepath = file_info["path"]
        
        # Load conversation data
        self.conv_data = load_conversation(filepath)
        
        # Record original message count
        self.original_msg_count = len(self.conv_data.get("recent_conversations", []))
        
        # Get character names
        chars = self.conv_data.get("characters", [])
        name1, name2 = None, None
        personality1, personality2 = "", ""
        for ch in chars:
            if "name1" in ch:
                name1 = ch["name1"]
                personality1 = ch.get("personality", "")
            if "name2" in ch:
                name2 = ch["name2"]
                personality2 = ch.get("personality", "")
        
        self.user_name = name1 or "User"
        self.model_name = name2 or "Assistant"
        
        # Set output path
        output_topic_dir = os.path.join(OUTPUT_BASE_DIR, turn, topic)
        os.makedirs(output_topic_dir, exist_ok=True)
        self.output_path = os.path.join(output_topic_dir, filename)
        self.html_path = os.path.join(output_topic_dir, filename.replace(".json", ".html"))
        
        # Initialize time tracking
        conversations = self.conv_data.get("recent_conversations", [])
        if conversations:
            last_ts = conversations[-1].get("timestamp", "")
            self.last_history_dt = parse_timestamp(last_ts)
        else:
            self.last_history_dt = None
        self.last_real_time = datetime.now()
        
        # Update UI
        self.progress_label.config(text=f"Progress: {index + 1}/{self.total_files}")
        self.topic_label.config(text=f"{turn} - {topic}")
        self.turn_label.config(text=f"Rounds: 0/{self.turns_per_conv}")
        
        # Clear chat display
        self.chat_display.config(state=NORMAL)
        self.chat_display.delete("1.0", END)
        self.chat_display.config(state=DISABLED)
        
        # Display history
        self.load_history()
        
        # Display topic and user personality
        conv_topic = self.conv_data.get("topic", "")
        self.update_persona_display(conv_topic, personality1)
        
        # Display system message
        self.append_system_message(f"--- Start of Conversation [{index + 1}/{self.total_files}] ---")
        self.append_meta(f"Loaded: {topic}/{filename}")
    
    def load_history(self):
        """Display history messages"""
        self.chat_display.config(state=NORMAL)
        for item in self.conv_data.get("recent_conversations", []):
            role = item.get("role", "")
            content = item.get("content", "")
            timestamp = item.get("timestamp", "")
            time_str = timestamp.split(" ")[-1] if timestamp else ""
            
            if role == self.user_name:
                if time_str:
                    self.chat_display.insert(END, f"[{time_str}] ", "user_time")
                self.chat_display.insert(END, f"{role}\n", "user_name")
                self.chat_display.insert(END, f"{content}\n\n", "user_msg")
            else:
                self.chat_display.insert(END, f"{role}", "model_name")
                if time_str:
                    self.chat_display.insert(END, f" [{time_str}]", "model_time")
                self.chat_display.insert(END, "\n")
                self.chat_display.insert(END, f"{content}\n\n", "model_msg")
        
        self.chat_display.config(state=DISABLED)
        self.chat_display.see(END)
    
    def update_persona_display(self, topic, user_personality):
        self.persona_display.config(state=NORMAL)
        self.persona_display.delete("1.0", END)
        self.persona_display.insert(END, f"Topic:\n{topic}\n\n", "persona")
        self.persona_display.insert(END, f"{self.user_name} persona:\n{user_personality}", "persona")
        self.persona_display.config(state=DISABLED)
    
    def append_system_message(self, text):
        self.chat_display.config(state=NORMAL)
        self.chat_display.insert(END, f"\n{text}\n\n", "system")
        self.chat_display.config(state=DISABLED)
        self.chat_display.see(END)
    
    def append_meta(self, text):
        time_str = datetime.now().strftime("%H:%M:%S")
        self.meta_display.config(state=NORMAL)
        self.meta_display.insert(END, f"[{time_str}] ", "time")
        self.meta_display.insert(END, f"{text}\n", "meta")
        self.meta_display.config(state=DISABLED)
        self.meta_display.see(END)
    
    def on_enter(self, event):
        if not event.state & 0x1:
            self.send_message()
            return "break"
    
    def send_message(self):
        user_input = self.input_field.get("1.0", END).strip()
        if not user_input:
            return
        
        self.input_field.delete("1.0", END)
        
        now_real = datetime.now()
        time_str = now_real.strftime("%H:%M:%S")
        
        # Stop previous thread
        if self.model_thread and self.model_thread.is_alive():
            if self.model_stop_event:
                self.model_stop_event.set()
            self.model_thread.join(timeout=1)
        
        # Display user message
        self.chat_display.config(state=NORMAL)
        self.chat_display.insert(END, f"[{time_str}] ", "user_time")
        self.chat_display.insert(END, f"{self.user_name}\n", "user_name")
        self.chat_display.insert(END, f"{user_input}\n\n", "user_msg")
        self.chat_display.config(state=DISABLED)
        self.chat_display.see(END)
        
        # Add to conversation
        user_logical_dt = logical_timestamp(now_real, self.last_history_dt, self.last_real_time)
        self.conv_data.setdefault("recent_conversations", []).append({
            "timestamp": user_logical_dt.strftime(TIME_FORMAT),
            "role": self.user_name,
            "content": user_input,
        })
        self.last_history_dt = user_logical_dt
        self.last_real_time = now_real
        
        # Increase round count
        self.current_turn += 1
        self.turn_label.config(text=f"Rounds: {self.current_turn}/{self.turns_per_conv}")
        
        # Save (only save new messages)
        self.save_new_messages()
        
        # Record current conversation index
        current_conv_index = self.current_index
        
        # Start model response thread
        self.model_stop_event = threading.Event()
        self.model_thread = threading.Thread(
            target=self.handle_model_response,
            args=(self.model_stop_event, current_conv_index),
            daemon=True
        )
        self.model_thread.start()
    
    def handle_model_response(self, stop_event, expected_index):
        """Handle model response, expected_index to prevent content mixing"""
        chat_config = CONFIG.get("chat", {})
        max_model_turns = chat_config.get("max_model_turns", 3)
        
        for turn_idx in range(max_model_turns):
            if stop_event.is_set() or self.current_index != expected_index:
                break
            
            system_prompt = build_filled_prompt(self.template, self.conv_data)
            
            try:
                raw_reply, api_elapsed = call_model(system_prompt)
            except Exception as e:
                self.root.after(0, self.append_meta, f"API error: {e}")
                break
            
            if stop_event.is_set() or self.current_index != expected_index:
                break
            
            reasoning, response_text, is_wait = extract_response_parts(raw_reply)
            
            if response_text:
                # Delay simulation: think token × k_think, reply character × k_type
                think_len = len(reasoning) if reasoning else 0
                response_len = len(response_text)
                
                k_think = chat_config.get("k_think", 0.05)
                k_type = chat_config.get("k_type", 0.25)
                think_time = think_len * k_think
                type_time = response_len * k_type
                simulated_time = think_time + type_time
                delay = max(0, max(simulated_time, api_elapsed) - api_elapsed)
                print(f"[Delay] think_time={think_time:.2f}s, type_time={type_time:.2f}s, api_elapsed={api_elapsed:.2f}s, delay={delay:.2f}s")
                
                if delay > 0 and not stop_event.is_set():
                    waited = 0
                    while waited < delay and not stop_event.is_set():
                        time_module.sleep(0.1)
                        waited += 0.1
                
                # Check if interrupted or conversation switched
                if stop_event.is_set() or self.current_index != expected_index:
                    break
                
                now_real = datetime.now()
                model_logical_dt = logical_timestamp(now_real, self.last_history_dt, self.last_real_time)
                time_str = now_real.strftime("%H:%M:%S")
                
                # Check again (before modifying data)
                if self.current_index != expected_index:
                    break
                
                # Display model message
                self.root.after(0, lambda t=response_text, ts=time_str, idx=expected_index: 
                    self.append_model_message_safe(t, ts, idx))
                
                # Add to conversation
                self.conv_data.setdefault("recent_conversations", []).append({
                    "timestamp": model_logical_dt.strftime(TIME_FORMAT),
                    "role": self.model_name,
                    "content": response_text,
                })
                self.last_history_dt = model_logical_dt
                self.last_real_time = now_real
                
                # Save (only save new messages)
                self.root.after(0, lambda idx=expected_index: self.save_new_messages_safe(idx))
                
                if turn_idx + 1 >= max_model_turns:
                    self.root.after(0, self.append_meta, f"Reached {max_model_turns} reply limits")
                    break
                
                continue
            
            if is_wait:
                self.root.after(0, self.append_meta, f"{self.model_name} chose to wait")
                break
            
            break
        
        # Check if current conversation is complete
        if self.current_index == expected_index:
            self.root.after(0, lambda idx=expected_index: self.check_turn_complete_safe(idx))
    
    def append_model_message(self, text, time_str):
        self.chat_display.config(state=NORMAL)
        self.chat_display.insert(END, f"{self.model_name}", "model_name")
        self.chat_display.insert(END, f" [{time_str}]", "model_time")
        self.chat_display.insert(END, "\n")
        self.chat_display.insert(END, f"{text}\n\n", "model_msg")
        self.chat_display.config(state=DISABLED)
        self.chat_display.see(END)
    
    def append_model_message_safe(self, text, time_str, expected_index):
        """Display message with index check"""
        if self.current_index != expected_index:
            return
        self.append_model_message(text, time_str)
    
    def save_new_messages(self):
        """Save only new messages"""
        all_conversations = self.conv_data.get("recent_conversations", [])
        new_messages = all_conversations[self.original_msg_count:]
        
        # Build output data
        output_data = {
            "characters": self.conv_data.get("characters", []),
            "topic": self.conv_data.get("topic", ""),
            "recent_conversations": new_messages
        }
        
        save_conversation(self.output_path, output_data)
        generate_html(output_data, self.html_path)
    
    def save_new_messages_safe(self, expected_index):
        """Save with index check"""
        if self.current_index != expected_index:
            return
        self.save_new_messages()
    
    def check_turn_complete(self):
        """Check if current conversation is complete"""
        if self.current_turn >= self.turns_per_conv:
            self.append_meta(f"Completed {self.turns_per_conv} rounds, switching to next conversation")
            self.append_system_message(f"--- Conversation Complete ({self.current_turn} rounds) ---")
            self.root.after(1000, lambda: self.load_conversation_at_index(self.current_index + 1))
    
    def check_turn_complete_safe(self, expected_index):
        """Check if current conversation is complete"""
        if self.current_index != expected_index:
            return
        self.check_turn_complete()
    
    def skip_current(self):
        """Skip current conversation"""
        self.append_meta("Skipping current conversation")
        if self.model_thread and self.model_thread.is_alive():
            if self.model_stop_event:
                self.model_stop_event.set()
        self.load_conversation_at_index(self.current_index + 1)


def main():
    root = Tk()
    app = BatchHumanChatApp(root, turns_per_conv=20)  # Updated to 20 rounds per conversation
    app.json_files = [{
        "turn": "",
        "topic": "",
        "filename": "conversation_test.json",
        "path": "conversation_test.json"
    }]
    app.total_files = 1
    app.load_conversation_at_index(0)
    root.mainloop()


if __name__ == "__main__":
    main()
