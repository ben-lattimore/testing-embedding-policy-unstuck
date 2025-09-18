#!/usr/bin/env python3
from transcript_to_embeddings import TranscriptParser

# Test the full parser
parser = TranscriptParser()

print("Testing full parser on TEXT.md:")
try:
    file_metadata, parsed_lines = parser.parse_file("TEXT.md")
    print(f"File metadata: {file_metadata}")
    print(f"Total parsed lines: {len(parsed_lines)}")
    
    # Show first few parsed lines
    for i, line in enumerate(parsed_lines[:10]):
        print(f"Line {i+1}: {line}")
    
    # Show conversation lines only
    conversation_lines = [line for line in parsed_lines if line.speaker and line.text]
    print(f"\nConversation lines: {len(conversation_lines)}")
    
    for i, line in enumerate(conversation_lines[:5]):
        print(f"Conv {i+1}: Speaker='{line.speaker}', Text='{line.text[:50]}...'")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()