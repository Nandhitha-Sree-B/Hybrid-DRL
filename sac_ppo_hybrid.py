# sac_ppo_hybrid.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import random
import warnings
warnings.filterwarnings("ignore")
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

# --- Actor (Shared for SAC & PPO) ---
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = torch.relu(self.l1(state))
        x = torch.relu(self.l2(x))
        mean = self.mean(x)
        log_std = self.log_std(x).clamp(-20, 2)
        std = log_std.exp()
        return mean, std

    def sample(self, state):
        mean, std = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        x_t = dist.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action
        log_prob = dist.log_prob(x_t) - torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob, dist


# --- Value Network for PPO ---
class Value(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, state):
        return self.net(state)

# --- Critic Q-Network (SAC style) ---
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

# --- Replay Buffer for PPO ---
class PPOBuffer:
    def __init__(self):
        self.buffer = []

    def add(self, transition):
        self.buffer.append(transition)

    def sample(self):
        states, actions, rewards, next_states, dones, log_probs = zip(*self.buffer)
        return map(lambda x: torch.FloatTensor(x).to(DEVICE), (states, actions, rewards, next_states, dones, log_probs))

    def clear(self):
        self.buffer.clear()

# --- SAC + PPO Hybrid Agent ---
class SAC_PPO_Hybrid:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(DEVICE)
        self.critic = Critic(state_dim, action_dim).to(DEVICE)
        self.value = Value(state_dim).to(DEVICE)

        self.actor_optim = optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=3e-4)
        self.value_optim = optim.Adam(self.value.parameters(), lr=3e-4)

        self.buffer = PPOBuffer()
        self.discount = 0.99
        self.clip_ratio = 0.2
        self.entropy_weight = 0.01

    def select_action(self, state, deterministic=False):
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(DEVICE)
        action, log_prob, dist = self.actor.sample(state_tensor)

        if deterministic:
            return action.cpu().data.numpy().flatten(), None, None
        else:
            log_prob_val = float(log_prob.cpu().item()) if log_prob is not None else None
            return action.cpu().data.numpy().flatten(), log_prob_val, dist





    def train(self, epochs=10):
        states, actions, rewards, next_states, dones, old_log_probs = self.buffer.sample()
        returns = rewards + self.discount * self.value(next_states).squeeze() * (1 - dones)
        advantages = returns - self.value(states).squeeze()

        for _ in range(epochs):
            sampled_actions, new_log_probs, _ = self.actor.sample(states)
            ratio = torch.exp(new_log_probs.squeeze() - old_log_probs.detach())
            surr1 = ratio * advantages.detach()
            surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages.detach()
            actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_weight * new_log_probs.mean()

            self.actor_optim.zero_grad()
            actor_loss.backward()
            self.actor_optim.step()

            q1, q2 = self.critic(states, actions)
            target_q = rewards.unsqueeze(1) + self.discount * self.value(next_states).detach() * (1 - dones.unsqueeze(1))
            critic_loss = nn.MSELoss()(q1, target_q) + nn.MSELoss()(q2, target_q)

            self.critic_optim.zero_grad()
            critic_loss.backward()
            self.critic_optim.step()

            value_loss = nn.MSELoss()(self.value(states).squeeze(), returns.detach())
            self.value_optim.zero_grad()
            value_loss.backward()
            self.value_optim.step()

        self.buffer.clear()

# --- Utilities ---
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

        action, log_prob, _ = agent.select_action(state, deterministic=not is_training)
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
            agent.buffer.add((state, action, reward, state, float(end_time > row['Deadline']), log_prob))

        task_log.append({
            "task_id": row['Task_ID'], "fog_node": f"FogNode_{fog_idx+1}", "vm_id": f"VM_{vm_idx+1}",
            "start_time": start_time, "end_time": end_time,
            "deadline": row['Deadline'], "accuracy": row['Required_Accuracy'],
            "vm_global_id": fog_idx * VMS_PER_NODE + vm_idx
        })

    df = pd.DataFrame(task_log)
    phase = "train" if is_training else "test"
    df.to_csv(f"Model2/allocations_{phase}_epoch{epoch}_{level}.csv", index=False)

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
        print(f"[TEST | {level}] ✅", {k: v for k, v in clean_metrics.items() if k not in ["Epoch", "Phase"]})
        print("=" * 70 + "\n")
    else:
        print(f"[{phase.upper()} Epoch {epoch} | {level}] ✅", clean_metrics)

    return clean_metrics

def run_all_epochs(agent, task_levels, epochs=EPOCHS):
    encoder.fit(['Emergency', 'Monitoring', 'Imaging', 'Diagnosis', 'Reporting'])
    os.makedirs("Model2", exist_ok=True)
    train_metrics, test_metrics = [], []
    for level, count in task_levels.items():
        df = pd.read_csv(f"datasets/healthcare_tasks_{level}.csv")
        split = int(0.7 * len(df))
        train_df, test_df = df[:split], df[split:]

        for e in range(1, epochs + 1):
            train_metrics.append(run_model(agent, train_df, True, e, level))
            agent.train()

        test_metrics.append(run_model(agent, test_df, False, epochs + 1, level))

    pd.DataFrame(train_metrics).to_csv("Model2/performance_summary_sac_ppo_train.csv", index=False)
    pd.DataFrame(test_metrics).to_csv("Model2/performance_summary_sac_ppo_test.csv", index=False)

# --- Main ---
if __name__ == "__main__":
    print("🚀 Starting SAC + PPO Hybrid Scheduler...")
    task_levels = {
        'LOW': 3000, 'MEDIUM': 6000, 'HIGH': 9000,
        'VERY_HIGH': 12000, 'EXTREME': 15000
    }
    encoder = LabelEncoder()
    agent = SAC_PPO_Hybrid(state_dim=STATE_DIM, action_dim=ACTION_DIM, max_action=MAX_ACTION)
    run_all_epochs(agent, task_levels)
