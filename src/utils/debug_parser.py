#!/usr/bin/env python3
import re

# Test the regex patterns with actual lines
lines = [
    "1|Policy unstuck interview: Emma Silver - 2025/04/10 14:57 BST – Transcript 2",
    "2|Attendees", 
    "3|Emma Silver, Tom Hashemi",
    "4|Transcript",
    "5|Emma Silver: finally we got there.",
    "6|Tom Hashemi: recovered. Thanks is all mine.",
    "49|00:05:00"
]

speaker_pattern = re.compile(r'^(\d+)\|([A-Za-z ]+): (.+)$')
timestamp_pattern = re.compile(r'^(\d+)\|(\d{2}:\d{2}:\d{2})$')
general_pattern = re.compile(r'^(\d+)\|(.*)')

print("Testing patterns:")
for line in lines:
    print(f"\nLine: {line}")
    
    speaker_match = speaker_pattern.match(line)
    if speaker_match:
        print(f"  Speaker match: {speaker_match.groups()}")
        continue
        
    timestamp_match = timestamp_pattern.match(line)
    if timestamp_match:
        print(f"  Timestamp match: {timestamp_match.groups()}")
        continue
        
    general_match = general_pattern.match(line)
    if general_match:
        print(f"  General match: {general_match.groups()}")
    else:
        print(f"  No match!")