#!/usr/bin/env python3
import re
from transcript_to_embeddings import TranscriptParser

# Debug the file reading process
parser = TranscriptParser()

print("Reading TEXT.md file...")
with open("TEXT.md", 'r', encoding='utf-8') as f:
    lines = f.readlines()

print(f"Total lines read: {len(lines)}")
print("\nFirst 10 lines from file:")
for i, line in enumerate(lines[:10]):
    print(f"  {i+1}: '{line.strip()}'")

print(f"\nTesting _parse_line on first few lines:")
for i, line in enumerate(lines[:10]):
    line = line.strip()
    if not line:
        print(f"  Line {i+1}: Empty line, skipping")
        continue
        
    result = parser._parse_line(line)
    print(f"  Line {i+1}: '{line}' -> {result}")