from datetime import datetime, timedelta

# Input arrays
payout_times = ['00:28:30', '01:00:00', '01:31:00', '02:00:00', '02:29:00', '03:00:00',
                '03:35:30', '04:09:30', '04:45:30', '05:17:00', '05:51:15']

# Convert payout times to seconds
payout_seconds = [sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(':')))) for t in payout_times]

# Function to calculate race start times
def calculate_race_start_times():
    race_start_seconds = [0]  # First race starts at 00:00:00 (0 seconds)
    for payout_time in payout_seconds:
        race_start_seconds.append(payout_time)
    return race_start_seconds

# Read the input file (output_new.txt)
with open('output_new.txt', 'r') as infile:
    lines = infile.readlines()

# Parse output_new.txt into a dictionary {time_in_seconds: horse_numbers}
data = {}
for line in lines:
    if ':' in line:
        key, value = line.strip().split(':')
        data[int(key)] = value.strip()

# Function to find paddock start times
def find_paddock_start_times(race_start_seconds):
    paddock_start_times = []
    for start_time in race_start_seconds:
        paddock_start_time = None
        consecutive_count = 0
        prev_horse_num = None

        for key_time in sorted(data.keys()):  # Sort the keys in ascending order
            if key_time >= start_time:  # Only consider times after the race start time
                current_horse_num = data[key_time]
                
                # Check if the current horse number matches the previous one
                if current_horse_num == prev_horse_num:
                    consecutive_count += 1
                else:
                    consecutive_count = 1  # Reset counter if horse number changes

                # Update the previous horse number
                prev_horse_num = current_horse_num

                # If we find 5 consecutive times with the same horse number, record the paddock start time
                if consecutive_count == 5:
                    paddock_start_time = key_time - 4  # Start of the 5 consecutive times
                    break

        paddock_start_times.append(paddock_start_time)
    return paddock_start_times

# Convert seconds to HH:MM:SS format
def seconds_to_time(seconds):
    return str(timedelta(seconds=seconds))

# Main process
race_start_seconds = calculate_race_start_times()
paddock_start_seconds = find_paddock_start_times(race_start_seconds)

# Convert paddock start times to HH:MM:SS format
paddock_start_times = [seconds_to_time(sec) if sec is not None else 'N/A' for sec in paddock_start_seconds]

# Output the paddock start times
for i, paddock_time in enumerate(paddock_start_times):
    print(f"Race {i + 1} paddock start time: {paddock_time}") 