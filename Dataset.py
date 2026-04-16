import random
import pandas as pd
import os

# Fog node and VM specs
NUM_FOG_NODES = 10
VMS_PER_NODE = 10

# Medical categories
medical_types = ['Emergency', 'Monitoring', 'Imaging', 'Diagnosis', 'Reporting']

# Accuracy requirements based on task type
accuracy_map = {
    'Emergency': 0.95,
    'Monitoring': 0.80,
    'Imaging': 0.90,
    'Diagnosis': 0.92,
    'Reporting': 0.85
}

# VM Spec Generation
def generate_vm_specs():
    return {
        "CPU": random.randint(2, 8),         # Cores
        "RAM": random.randint(4, 16),        # GB
        "Bandwidth": random.randint(100, 1000)  # Mbps
    }

def generate_task(task_id, level):
    medical_type = random.choice(medical_types)
    urgency = random.randint(1, 5)

    return {
        "Task_ID": task_id,
        "CPU_Req": random.uniform(0.5, 4.0),        # Cores
        "RAM_Req": random.uniform(0.5, 8.0),        # GB
        "Deadline": random.randint(1000, 5000),     # in milliseconds
        "Medical_Type": medical_type,
        "Urgency": urgency,
        "Required_Accuracy": accuracy_map[medical_type],
        "Data_Size_MB": random.randint(10, 500),
        "Level": level
    }

# Task Level Mapping
task_levels = {
    'LOW': 3000,
    'MEDIUM': 6000,
    'HIGH': 9000,
    'VERY_HIGH': 12000,
    'EXTREME': 15000
}

# Generate VMs for each Fog Node
fog_nodes = {}
for node_id in range(1, NUM_FOG_NODES + 1):
    fog_nodes[f"FogNode_{node_id}"] = [
        generate_vm_specs() for _ in range(VMS_PER_NODE)
    ]

# Save VM configs
vm_df_rows = []
for fog_node, vms in fog_nodes.items():
    for vm_id, vm in enumerate(vms):
        vm_df_rows.append({
            "Fog_Node": fog_node,
            "VM_ID": f"{fog_node}_VM{vm_id+1}",
            **vm
        })
vm_df = pd.DataFrame(vm_df_rows)
os.makedirs("datasets", exist_ok=True)
vm_df.to_csv("datasets/fog_vm_config.csv", index=False)

# Generate Healthcare Task Dataset for Each Level
for level, task_count in task_levels.items():
    tasks = [generate_task(task_id=i+1, level=level) for i in range(task_count)]
    task_df = pd.DataFrame(tasks)
    task_df.to_csv(f"datasets/healthcare_tasks_{level}.csv", index=False)

print("✅ Fog VM Config and Healthcare Task Datasets generated in 'datasets/' folder.")
