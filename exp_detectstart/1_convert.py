import os
from datetime import datetime

# Input arrays
post_times = ['00:21:00', '00:51:15', '01:21:30', '01:51:30', '02:21:15', '02:53:00',
              '03:26:00', '03:58:00', '04:33:00', '05:09:30', '05:43:00']
payout_times = ['00:28:30', '01:00:00', '01:31:00', '02:00:00', '02:29:00', '03:00:00',
                '03:35:30', '04:09:30', '04:45:30', '05:17:00', '05:51:15']

# Convert times to seconds for easier comparison
post_seconds = [sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(':')))) for t in post_times]
payout_seconds = [sum(int(x) * 60 ** i for i, x in enumerate(reversed(t.split(':')))) for t in payout_times]

# Delete the output file if it already exists
output_file = 'output_new.txt'
if os.path.exists(output_file):
    os.remove(output_file)

# Read the input file
with open('output_horse_numbers.txt', 'r') as infile:
    lines = infile.readlines()

filtered_lines = []

# Process each line in the file
for line in lines:
    if ':' in line:
        key, value = line.strip().split(':')
        key_time = int(key)  # Convert the key to an integer (seconds)

        # Check if the key_time is outside the post and payout time ranges
        keep = True
        for start, end in zip(post_seconds, payout_seconds):
            if start <= key_time <= end:
                keep = False
                break

        # Additional check: Remove lines where the horse number is `0`
        horse_numbers = value.strip().split(',')  # Split horse numbers by ','
        if '0' in horse_numbers:  # Check if '0' is one of the horse numbers
            keep = False

        # Add to the filtered list if the line should be kept
        if keep:
            filtered_lines.append(line)

# Write the filtered output to a new file
with open(output_file, 'w') as outfile:
    outfile.writelines(filtered_lines)

print(f"Filtered entries have been saved to {output_file}.")