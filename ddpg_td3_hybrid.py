# ddpg_td3_hybrid.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import random
from sklearn.preprocessing import LabelEncoder

# --- Environment Setup ---
NUM_NODES = 10
VMS_PER_NODE = 10
TOTAL_VMS = NUM_NODES * VMS_PER_NODE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STATE_DIM = 7
ACTION_DIM = 2
MAX_ACTION = 1.0
EPOCHS = 10

# --- Actor (Deterministic, like DDPG) ---
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim),
            nn.Tanh()
        )
        self.max_action = max_action

    def forward(self, state):
        return self.max_action * self.net(state)

    def sample(self, state):
        action = self.forward(state)
        return action, None, None


# --- Twin Critic (TD3) ---
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        return self.q1(sa), self.q2(sa)

# --- Replay Buffer ---
class ReplayBuffer:
    def __init__(self, size=1e6):
        self.buffer = []
        self.max_size = int(size)
        self.ptr = 0

    def add(self, transition):
        if len(self.buffer) < self.max_size:
            self.buffer.append(transition)
        else:
            self.buffer[self.ptr] = transition
            self.ptr = (self.ptr + 1) % self.max_size

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return map(np.stack, zip(*batch))

# --- DDPG + TD3 Hybrid Agent ---
class DDPG_TD3_Hybrid:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(DEVICE)
        self.actor_target = Actor(state_dim, action_dim, max_action).to(DEVICE)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = Critic(state_dim, action_dim).to(DEVICE)
        self.critic_target = Critic(state_dim, action_dim).to(DEVICE)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=3e-4)

        self.replay_buffer = ReplayBuffer()
        self.discount = 0.99
        self.tau = 0.005
        self.policy_noise = 0.2
        self.noise_clip = 0.5
        self.policy_freq = 2
        self.total_it = 0

    def select_action(self, state, deterministic=False):
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(DEVICE)

        # Unpack if actor returns a tuple
        actor_output = self.actor(state_tensor)
        if isinstance(actor_output, tuple):
            action = actor_output[0]
        else:
            action = actor_output

        action = action.cpu().data.numpy().flatten()

        if not deterministic:
            action += np.random.normal(0, 0.1, size=action.shape)
            action = np.clip(action, -self.actor.max_action, self.actor.max_action)

        return action, None, None


    def train(self, batch_size=256):
        if len(self.replay_buffer.buffer) < batch_size:
            return

        state, action, next_state, reward, done = self.replay_buffer.sample(batch_size)
        state = torch.FloatTensor(state).to(DEVICE)
        action = torch.FloatTensor(action).to(DEVICE)
        next_state = torch.FloatTensor(next_state).to(DEVICE)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(DEVICE)
        done = torch.FloatTensor(done).unsqueeze(1).to(DEVICE)

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-MAX_ACTION, MAX_ACTION)
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            target_Q = reward + (1 - done) * self.discount * torch.min(target_Q1, target_Q2)

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = nn.MSELoss()(current_Q1, target_Q) + nn.MSELoss()(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.q1(torch.cat([state, self.actor(state)], 1)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        self.total_it += 1

# --- Utils ---
def normalize(val, min_val, max_val): return (val - min_val) / (max_val - min_val + 1e-6)

def run_model(agent, task_df, is_training=True, epoch=0, level="UNKNOWN"):
    vm_usage = np.zeros((NUM_NODES, VMS_PER_NODE))
    task_log = []

    for _, row in task_df.iterrows():
        state = np.array([
            normalize(row['CPU_Req'], 0.5, 4.0),
            normalize(row['RAM_Req'], 0.5, 8.0),
            normalize(row['Deadline'], 1000, 5000),
            normalize(row['Data_Size_MB'], 10, 500),
            normalize(vm_usage.mean(), 0, 1000),
            normalize(row['Urgency'], 1, 5),
            encoder.transform([row['Medical_Type']])[0] / 4
        ])

        action, _, _ = agent.select_action(state, deterministic=not is_training)
        fog_idx = min(NUM_NODES - 1, max(0, int((action[0] + 1) / 2 * NUM_NODES)))
        vm_idx = min(VMS_PER_NODE - 1, max(0, int((action[1] + 1) / 2 * VMS_PER_NODE)))
        start_time = vm_usage[fog_idx][vm_idx]
        exec_time = row['Data_Size_MB'] * 0.1 + row['CPU_Req'] * 2
        end_time = start_time + exec_time
        vm_usage[fog_idx][vm_idx] = end_time

        reward = row['Required_Accuracy'] * 10 - (end_time - start_time) / row['Deadline'] * 10
        reward -= 5.0 * int(end_time > row['Deadline']) + np.std(vm_usage) / 1000
        reward = np.clip(reward, -10, 10)

        if is_training:
            agent.replay_buffer.add((state, action, state, reward, float(end_time > row['Deadline'])))

        task_log.append({
            "task_id": row['Task_ID'], "fog_node": f"FogNode_{fog_idx+1}", "vm_id": f"VM_{vm_idx+1}",
            "start_time": start_time, "end_time": end_time,
            "deadline": row['Deadline'], "accuracy": row['Required_Accuracy'],
            "vm_global_id": fog_idx * VMS_PER_NODE + vm_idx
        })

    df = pd.DataFrame(task_log)
    phase = "train" if is_training else "test"
    df.to_csv(f"Model3/allocations_{phase}_epoch{epoch}_{level}.csv", index=False)

    makespan = df['end_time'].max()
    total_exec = (df['end_time'] - df['start_time']).sum()
    # --- Compute Balanced Load Score ---
    load_distribution = np.bincount(df['vm_global_id'], minlength=TOTAL_VMS)
    load_std = np.std(load_distribution)
    max_std_possible = np.std([len(df)] + [0] * (TOTAL_VMS - 1))  # worst case
    load_balance_score = round(100 * (1 - (load_std / (max_std_possible + 1e-6))), 2)
    active_vms = len(np.unique(df['vm_global_id']))
    effective_total = active_vms * makespan
    metrics = {
        "Makespan": round(makespan, 2),
        "Execution Time": round(total_exec, 2),
        "Resource Utilization": round(total_exec / (effective_total + 1e-6) * 100, 2),
        "Energy Consumption": round(total_exec * 0.5, 2),
        "Cost": round(total_exec * 0.2, 2),
        "Throughput": round(len(df) / makespan, 2),
        "Medical Accuracy": round(df['accuracy'].mean(), 2),
        "Avg Latency": round((df['end_time'] - df['start_time']).mean(), 2),
        "Deadline Compliance": round((df['end_time'] - df['start_time'] <= df['deadline']).mean(), 2),
        "Load Balancing Score": load_balance_score,

        "Epoch": epoch,
        "Level": level,
        "Phase": phase
    }

    clean_metrics = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in metrics.items()}

    if phase == "test":
        print("\n" + "=" * 70)
        test_display = {k: v for k, v in clean_metrics.items() if k not in ["Epoch", "Phase"]}
        print(f"[TEST | {level}] ✅", test_display)
        print("=" * 70 + "\n")
    else:
        print(f"[{phase.upper()} Epoch {epoch} | {level}] ✅", clean_metrics)

    return clean_metrics

def run_all_epochs(agent, task_levels, epochs=EPOCHS):
    encoder.fit(['Emergency', 'Monitoring', 'Imaging', 'Diagnosis', 'Reporting'])
    os.makedirs("Model3", exist_ok=True)
    train_metrics, test_metrics = [], []

    for level, count in task_levels.items():
        df = pd.read_csv(f"datasets/healthcare_tasks_{level}.csv")
        split = int(0.7 * len(df))
        train_df, test_df = df[:split], df[split:]

        for e in range(1, epochs + 1):
            train_metrics.append(run_model(agent, train_df, True, e, level))
            agent.train()
        test_metrics.append(run_model(agent, test_df, False, epochs + 1, level))
    pd.DataFrame(train_metrics).to_csv("Model3/performance_summary_ddpg_td3_train.csv", index=False)
    pd.DataFrame(test_metrics).to_csv("Model3/performance_summary_ddpg_td3_test.csv", index=False)

# --- Main ---
if __name__ == "__main__":
    print("🚀 Starting DDPG + TD3 Hybrid Scheduler...")
    task_levels = {
        'LOW': 3000, 'MEDIUM': 6000, 'HIGH': 9000,
        'VERY_HIGH': 12000, 'EXTREME': 15000
    }
    encoder = LabelEncoder()
    agent = DDPG_TD3_Hybrid(state_dim=STATE_DIM, action_dim=ACTION_DIM, max_action=MAX_ACTION)
    run_all_epochs(agent, task_levels)
