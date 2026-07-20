import customtkinter as ctk
import time
import torch
import torch.nn as nn
import torch.optim as optim
import csv
import os
import numpy as np
import hashlib
from tkinter import messagebox

# ---------------- CONFIGURATION ----------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

TARGET_TEXT = "secure biometric typing login"
DATA_DIR = "vault"
MODEL_DIR = "models"
USER_DB = "users.csv"

for folder in [DATA_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

if not os.path.exists(USER_DB):
    with open(USER_DB, "w", newline="") as f:
        pass 

# ---------------- CRYPTO & MATH ----------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

class BiometricNet(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def normalize_features(sample):
    # Simply divide by a constant so the AI gets values between 0 and 1
    # This keeps the 'absolute speed' information intact
    return np.array(sample, dtype=np.float32) / 1.0

# ---------------- CORE LOGIC ----------------
class TypingAuthApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Sentinel Keystroke Auth")
        self.geometry("600x550")
        
        self.timings = []
        self.last_key_time = 0
        
        self.setup_ui()

    def setup_ui(self):
        self.tabview = ctk.CTkTabview(self, width=500)
        self.tabview.pack(pady=20, padx=20, fill="both", expand=True)
        
        self.tabview.add("Login")
        self.tabview.add("Register/Train")
        
        self.build_login_tab()
        self.build_register_tab()

    def build_login_tab(self):
        parent = self.tabview.tab("Login")
        ctk.CTkLabel(parent, text="MEMBER ACCESS", font=("Arial", 24, "bold")).pack(pady=20)
        self.l_user = ctk.CTkEntry(parent, placeholder_text="Username", width=250)
        self.l_user.pack(pady=10)
        self.l_pass = ctk.CTkEntry(parent, placeholder_text="Password", show="*", width=250)
        self.l_pass.pack(pady=10)
        ctk.CTkLabel(parent, text=f"Type: {TARGET_TEXT}", font=("Arial", 12, "italic")).pack(pady=5)
        self.l_typing = ctk.CTkEntry(parent, placeholder_text="Type phrase here...", width=350)
        self.l_typing.pack(pady=10)
        self.l_typing.bind("<KeyPress>", self.record_time)
        ctk.CTkButton(parent, text="AUTHORIZE", command=self.handle_login).pack(pady=20)

    def build_register_tab(self):
        parent = self.tabview.tab("Register/Train")
        ctk.CTkLabel(parent, text="ENROLL BIOMETRICS", font=("Arial", 20, "bold")).pack(pady=15)
        self.r_user = ctk.CTkEntry(parent, placeholder_text="New Username", width=250)
        self.r_user.pack(pady=5)
        self.r_pass = ctk.CTkEntry(parent, placeholder_text="New Password", show="*", width=250)
        self.r_pass.pack(pady=5)
        self.r_typing = ctk.CTkEntry(parent, placeholder_text=f"Type: {TARGET_TEXT}", width=350)
        self.r_typing.pack(pady=10)
        self.r_typing.bind("<KeyPress>", self.record_time)
        btn_frame = ctk.CTkFrame(parent, fg_color="transparent")
        btn_frame.pack(pady=10)
        ctk.CTkButton(btn_frame, text="Capture Sample", command=self.save_sample).grid(row=0, column=0, padx=5)
        ctk.CTkButton(btn_frame, text="Finalize & Train", command=self.train_user_model, fg_color="#2fa572").grid(row=0, column=1, padx=5)

    def record_time(self, event):
        curr = time.time()
        # Initial keypress logic
        if not self.timings and self.last_key_time == 0:
            self.last_key_time = curr
            return
        
        # Calculate interval between keys
        interval = curr - self.last_key_time
        self.timings.append(interval)
        self.last_key_time = curr

    def save_sample(self):
        username = self.r_user.get().strip()
        password = self.r_pass.get().strip()
        typed = self.r_typing.get().strip()
        
        if not username or not password:
            messagebox.showerror("Error", "Username/Password required")
            return

        if typed != TARGET_TEXT or len(self.timings) < 10:
            messagebox.showwarning("Warning", "Typing mismatch or insufficient data.")
            self.reset_inputs()
            return

        self.update_user_db(username, password)
        file_path = f"{DATA_DIR}/{username}.csv"
        is_new = not os.path.exists(file_path)
        
        with open(file_path, "a", newline="") as f:
            writer = csv.writer(f)
            if is_new: writer.writerow([f"t{i}" for i in range(10)])
            writer.writerow(self.timings[:10])
            
        messagebox.showinfo("Success", f"Sample saved for {username}!")
        self.reset_inputs()

    def update_user_db(self, username, password):
        users = []
        if os.path.exists(USER_DB):
            with open(USER_DB, "r") as f:
                reader = csv.reader(f)
                users = [row[0] for row in reader if row]
        
        if username not in users:
            with open(USER_DB, "a", newline="") as f:
                csv.writer(f).writerow([username, hash_password(password)])

    def train_user_model(self):
        username = self.r_user.get().strip()
        data_path = f"{DATA_DIR}/{username}.csv"
        
        if not os.path.exists(data_path):
            messagebox.showerror("Error", "No samples found.")
            return

        pos_data = []
        with open(data_path, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                pos_data.append(normalize_features([float(x) for x in row]))

        if len(pos_data) < 3:
            messagebox.showerror("Error", "Need at least 3 samples.")
            return

        neg_data = [np.random.normal(0.5, 0.3, 10) for _ in range(len(pos_data))]
        X = torch.tensor(np.vstack((pos_data, neg_data)), dtype=torch.float32)
        y = torch.tensor([[1.0]]*len(pos_data) + [[0.0]]*len(neg_data), dtype=torch.float32)

        model = BiometricNet()
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.BCELoss()

        for _ in range(250):
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()

        torch.save(model.state_dict(), f"{MODEL_DIR}/{username}.pth")
        messagebox.showinfo("Success", "Model Ready!")

    def handle_login(self):
        username = self.l_user.get().strip()
        password = self.l_pass.get().strip()
        typed = self.l_typing.get().strip()
        model_path = f"{MODEL_DIR}/{username}.pth"

        authenticated = False
        if os.path.exists(USER_DB):
            hp = hash_password(password)
            with open(USER_DB, "r") as f:
                for row in csv.reader(f):
                    if row and row[0] == username and row[1] == hp:
                        authenticated = True
                        break
        
        if not authenticated:
            messagebox.showerror("Denied", "Invalid Credentials")
            return

        if not os.path.exists(model_path) or typed != TARGET_TEXT or len(self.timings) < 10:
            messagebox.showerror("Denied", "Biometric training missing or typing error")
            self.reset_inputs()
            return

        model = BiometricNet()
        model.load_state_dict(torch.load(model_path))
        model.eval()

        # Extract first 10 timings and normalize
        sample = normalize_features(self.timings[:10])
        input_tensor = torch.tensor([sample], dtype=torch.float32)
        
        with torch.no_grad():
            confidence = model(input_tensor).item()

        if confidence > 0.95:  # Change from 0.80 to 0.95
            messagebox.showinfo("Authorized", "✅ Biometric Match")

        else:
            messagebox.showerror("Denied", "❌ Biometric Mismatch")
        
        self.reset_inputs()

    def reset_inputs(self):
        self.timings = []
        self.last_key_time = 0
        self.l_typing.delete(0, "end")
        self.r_typing.delete(0, "end")

if __name__ == "__main__":
    app = TypingAuthApp()
    app.mainloop()