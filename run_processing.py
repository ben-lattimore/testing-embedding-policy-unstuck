#!/usr/bin/env python3
"""
Main Processing Script - Handles New File Structure
==================================================

Convenience script that runs the transcript processing with the new organized structure.
Automatically handles file paths and output directories.

Usage:
    python run_processing.py [mode] [input_file]
    
    Modes:
    - basic: Basic processing (src/transcript_to_embeddings.py)
    - enhanced: Enhanced processing (src/enhanced_transcript_to_embeddings.py) [default]
    - bertopic: BERTopic processing (src/bertopic_enhanced_transcript_to_embeddings.py)
    - preview: Preview chunks (src/utils/preview_chunks.py)
    - test: Test overlap improvements (tests/test_overlap_improvements.py)
    - compare: Compare chunking methods (src/chunking_comparison_analysis.py)

Examples:
    python run_processing.py enhanced data/TEXT.md
    python run_processing.py preview
    python run_processing.py test
"""

import os
import sys
import subprocess
from pathlib import Path

def run_processing(mode="enhanced", input_file="data/TEXT.md"):
    """Run processing with the specified mode."""
    
    # Get the project root directory
    project_root = Path(__file__).parent
    
    # Define mode mappings
    mode_scripts = {
        "basic": "src/transcript_to_embeddings.py",
        "enhanced": "src/enhanced_transcript_to_embeddings.py", 
        "references": "src/enhanced_transcript_to_embeddings_with_references.py",
        "bertopic": "src/bertopic_enhanced_transcript_to_embeddings.py",
        "preview": "src/utils/preview_chunks.py",
        "test": "tests/test_overlap_improvements.py",
        "compare": "src/chunking_comparison_analysis.py"
    }
    
    if mode not in mode_scripts:
        print(f"❌ Unknown mode: {mode}")
        print(f"Available modes: {', '.join(mode_scripts.keys())}")
        return False
    
    script_path = project_root / mode_scripts[mode]
    
    # Check if script exists
    if not script_path.exists():
        print(f"❌ Script not found: {script_path}")
        return False
    
    # Prepare the input file path
    if input_file and not input_file.startswith(('/', './')):
        input_file_path = project_root / input_file
    else:
        input_file_path = Path(input_file) if input_file else None
    
    # Check input file for processing modes
    if mode in ["basic", "enhanced", "references", "bertopic"]:
        if not input_file_path or not input_file_path.exists():
            print(f"❌ Input file not found: {input_file_path}")
            print("💡 Make sure your transcript file is in the data/ folder")
            return False
    
    print(f"🚀 Running {mode} processing...")
    print(f"📄 Script: {script_path}")
    if input_file_path:
        print(f"📁 Input: {input_file_path}")
    
    # Change to project directory for execution
    original_cwd = os.getcwd()
    os.chdir(project_root)
    
    try:
        # Create output directory if it doesn't exist
        output_dir = project_root / "output"
        output_dir.mkdir(exist_ok=True)
        
        # Run the script
        cmd = [sys.executable, str(script_path)]
        if input_file_path and mode not in ["preview", "test", "compare"]:
            # Handle different argument styles
            if mode == "references":
                cmd.extend(["--input-file", str(input_file_path)])
            else:
                cmd.append(str(input_file_path))
        
        result = subprocess.run(cmd, capture_output=False, text=True)
        
        if result.returncode == 0:
            print(f"✅ {mode.capitalize()} processing completed successfully!")
            print(f"📁 Check the output/ folder for results")
            return True
        else:
            print(f"❌ {mode.capitalize()} processing failed with return code {result.returncode}")
            return False
            
    except Exception as e:
        print(f"❌ Error running script: {str(e)}")
        return False
    finally:
        # Restore original working directory
        os.chdir(original_cwd)

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run transcript processing with organized file structure",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_processing.py enhanced data/TEXT.md
    python run_processing.py preview
    python run_processing.py test
    python run_processing.py compare
        """
    )
    
    parser.add_argument(
        "mode", 
        nargs="?", 
        default="enhanced",
        choices=["basic", "enhanced", "references", "bertopic", "preview", "test", "compare"],
        help="Processing mode (default: enhanced)"
    )
    
    parser.add_argument(
        "input_file",
        nargs="?", 
        default="data/TEXT.md",
        help="Input transcript file (default: data/TEXT.md)"
    )
    
    args = parser.parse_args()
    
    # Show available files in data directory
    data_dir = Path("data")
    if data_dir.exists() and args.mode in ["basic", "enhanced", "references", "bertopic"]:
        transcript_files = list(data_dir.glob("*.md"))
        if transcript_files:
            print(f"📁 Available transcript files in data/:")
            for file in transcript_files:
                print(f"   - {file}")
        print()
    
    success = run_processing(args.mode, args.input_file)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()