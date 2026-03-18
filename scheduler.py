# ============================================================
# SCHEDULER.PY
# Fixed version — sequence order now actually matters
# ============================================================

import random
import copy

MACHINES = ["M1", "M2", "M3", "M4"]
VEHICLES = ["V1", "V2"]


def generate_problem(n_jobs=5, ops_per_job=3, seed=None):
    if seed is not None:
        random.seed(seed)

    operations = []
    op_id = 1

    for job_num in range(1, n_jobs + 1):
        job_name = f"J{job_num}"
        # assign machines sequentially so multiple jobs share machines
        # this creates real contention — order now matters
        for op_num in range(ops_per_job):
            op = {
                "id": f"O{op_id}",
                "job": job_name,
                # cycle through machines so jobs compete for same machines
                "machine": MACHINES[op_num % len(MACHINES)],
                "vehicle": VEHICLES[op_id % len(VEHICLES)],
                "travel_time": random.randint(2, 15),
                "processing_time": random.randint(5, 30),
            }
            operations.append(op)
            op_id += 1

    return operations


def calculate_oct(ops):
    machine_free_at = {}
    job_free_at = {}
    vehicle_free_at = {}
    last_finish = 0

    for op in ops:
        machine = op["machine"]
        job = op["job"]
        vehicle = op["vehicle"]
        travel = op["travel_time"]
        process = op["processing_time"]

        machine_ready = machine_free_at.get(machine, 0)
        job_ready = job_free_at.get(job, 0)
        vehicle_ready = vehicle_free_at.get(vehicle, 0) + travel

        start_time = max(machine_ready, job_ready, vehicle_ready)
        finish_time = start_time + process

        machine_free_at[machine] = finish_time
        job_free_at[job] = finish_time
        vehicle_free_at[vehicle] = finish_time
        last_finish = max(last_finish, finish_time)

    return last_finish


def calculate_load_balance(ops):
    machine_free_at = {}
    job_free_at = {}
    vehicle_free_at = {}

    for op in ops:
        machine = op["machine"]
        job = op["job"]
        vehicle = op["vehicle"]
        travel = op["travel_time"]
        process = op["processing_time"]

        machine_ready = machine_free_at.get(machine, 0)
        job_ready = job_free_at.get(job, 0)
        vehicle_ready = vehicle_free_at.get(vehicle, 0) + travel

        start_time = max(machine_ready, job_ready, vehicle_ready)
        finish_time = start_time + process

        machine_free_at[machine] = finish_time
        job_free_at[job] = finish_time
        vehicle_free_at[vehicle] = finish_time

    # load balance = std dev of machine finish times
    # machines not used get finish time 0
    all_times = [machine_free_at.get(m, 0) for m in MACHINES]
    mean = sum(all_times) / len(all_times)
    variance = sum((t - mean) ** 2 for t in all_times) / len(all_times)
    std_dev = variance ** 0.5

    return round(std_dev, 2)


def combined_cost(ops, w1=0.7, w2=0.3):
    oct_val = calculate_oct(ops)
    lb_val = calculate_load_balance(ops)
    return round(w1 * oct_val + w2 * lb_val, 2)


if __name__ == "__main__":
    ops = generate_problem(n_jobs=5, ops_per_job=3, seed=42)
    print(f"Generated {len(ops)} operations")
    print(f"OCT:          {calculate_oct(ops)}")
    print(f"Load Balance: {calculate_load_balance(ops)}")
    print(f"Combined:     {combined_cost(ops)}")

    # verify that different orderings give different OCT
    # this confirms sequence order actually matters now
    import copy
    shuffled = copy.deepcopy(ops)
    random.shuffle(shuffled)
    print(f"\nShuffled OCT:          {calculate_oct(shuffled)}")
    print(f"Shuffled Load Balance: {calculate_load_balance(shuffled)}")
    print(f"Shuffled Combined:     {combined_cost(shuffled)}")
    print(f"\nAre they different? {combined_cost(ops) != combined_cost(shuffled)}")