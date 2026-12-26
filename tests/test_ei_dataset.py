#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aida-x-train-ei: Test script for generate_edge_impulse_dataset function
Tests the Edge Impulse dataset generation functionality using an existing config file
created by test_generate_config. Assumes all audio files and paths are present.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import os
import sys
import json

# Add project root to Python path to import modules
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)

from utils.dataset import generate_edge_impulse_dataset

def load_existing_config(config_path):
    """
    Load and validate an existing config file.

    Args:
        config_path (str): Path to the config file

    Returns:
        dict: Config data or None if invalid
    """
    try:
        if not os.path.exists(config_path):
            print(f"❌ Config file not found: {config_path}")
            return None

        with open(config_path, 'r') as f:
            config = json.load(f)

        print(f"✅ Config file loaded: {config_path}")

        # Validate required fields
        required_fields = ["model_config", "metadata", "params"]
        for field in required_fields:
            if field not in config:
                print(f"❌ Missing required field in config: {field}")
                return None

        print("✅ Config validation passed")
        return config

    except Exception as e:
        print(f"❌ Error loading config: {e}")
        return None

def validate_info_labels(info_labels_path, config):
    """
    Validate the generated Edge Impulse dataset output.

    Args:
        info_labels_path (str): Path to generated info.labels file
        config (dict): Config data to validate against

    Returns:
        bool: True if validation passes, False otherwise
    """
    try:
        # Get expected number of parameters
        n_params = config.get('params', {}).get('n', 0)
        expected_channels = 2 + n_params # Dry + Params + Target

        # Check if info.labels file exists
        if not os.path.exists(info_labels_path):
            print(f"❌ info.labels file not found: {info_labels_path}")
            return False

        # Load and validate JSON structure
        with open(info_labels_path, 'r') as f:
            info_labels = json.load(f)

        print("✅ info.labels file loaded successfully")

        # Validate required fields
        required_fields = ["version", "files"]
        for field in required_fields:
            if field not in info_labels:
                print(f"❌ Missing required field: {field}")
                return False

        print("✅ All required fields present")

        # Validate file entries
        file_entries = info_labels["files"]
        if not file_entries:
            print("❌ No file entries found")
            return False

        print(f"✅ Found {len(file_entries)} file entries")

        # Check for both training and testing splits using category field
        training_files = [f for f in file_entries if f.get("category") == "training"]
        testing_files = [f for f in file_entries if f.get("category") == "testing"]

        if not training_files:
            print("❌ No training files found")
            return False

        if not testing_files:
            print("❌ No testing files found")
            return False

        print(f"✅ Found {len(training_files)} training files and {len(testing_files)} testing files")

        # Validate individual file entries
        base_dir = os.path.dirname(info_labels_path)
        for entry in file_entries:
            required_entry_fields = ["path", "label", "category", "metadata"]
            for field in required_entry_fields:
                if field not in entry:
                    print(f"❌ File entry missing field: {field}")
                    return False

            # Check if audio file exists
            audio_path = os.path.join(base_dir, entry["path"])
            if not os.path.exists(audio_path):
                print(f"❌ Audio file not found: {audio_path}")
                return False

            # Validate metadata
            metadata = entry["metadata"]
            if "sampleRate" not in metadata or "channels" not in metadata:
                print(f"❌ Invalid metadata in entry: {entry['path']}")
                return False

            # Validate that all files have expected number of channels (2 + n_params)
            if metadata["channels"] != expected_channels:
                print(f"❌ File {entry['path']} should have {expected_channels} channels (n={n_params}), found {metadata['channels']}")
                return False

        print("✅ All file entries validation passed")
        print(f"✅ All files have {expected_channels} channels (Dry + {n_params} param(s) + Target)")

        return True

    except Exception as e:
        print(f"❌ Validation error: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_generate_edge_impulse_dataset(config_path):
    """
    Main test function for generate_edge_impulse_dataset.
    Assumes config file has been created by test_generate_config.

    Args:
        config_path (str): Path to existing config file

    Returns:
        bool: True if test passes, False otherwise
    """
    print("=" * 70)
    print("Testing generate_edge_impulse_dataset function")
    print("=" * 70)

    try:
        # Step 1: Load existing config file
        print("\n1. Loading existing config file...")
        config = load_existing_config(config_path)
        if config is None:
            return False

        # Step 2: Call generate_edge_impulse_dataset
        print("\n2. Calling generate_edge_impulse_dataset...")
        info_labels_path = generate_edge_impulse_dataset(config_path)

        if info_labels_path is None:
            print("❌ Dataset generation failed (missing files or error)")
            return False

        print(f"✅ Function completed successfully!")
        print(f"Generated info.labels at: {info_labels_path}")

        # Step 3: Validate output
        print("\n3. Validating output...")
        validation_passed = validate_info_labels(info_labels_path, config)

        if validation_passed:
            print("\n✅ ALL TESTS PASSED!")

            # Print summary
            print(f"\nSummary:")
            print(f"- Config file: {config_path}")
            print(f"- Output dataset: {os.path.dirname(info_labels_path)}")
            print(f"- info.labels: {info_labels_path}")

            return True
        else:
            print("\n❌ VALIDATION FAILED!")
            return False

    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False



if __name__ == "__main__":
    print("Running test_generate_edge_impulse_dataset.py...")

    # Set config path
    config_path = os.path.join(project_root, "configs", "foo_experiment_1_config.json")

    if not os.path.exists(config_path):
        print(f"\n❌ Config file not found: {config_path}")
        print("Please run test_generate_config.py first to create a config file.")
        sys.exit(1)

    # Run test with existing config
    print("\n" + "=" * 70)
    print("RUNNING EDGE IMPULSE DATASET GENERATION TEST")
    print("=" * 70)

    success = run_generate_edge_impulse_dataset(config_path)

    # Final results
    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    if success:
        print("🎉 TEST COMPLETED SUCCESSFULLY!")
        print("✅ Edge Impulse dataset generation: PASSED")
        print(f"ℹ️  Channel layout: 2 + n_params (Dry + {{n_params}} param(s) + Target)")
    else:
        print("❌ TEST FAILED!")
        print("❌ Edge Impulse dataset generation: FAILED")
    sys.exit(0 if success else 1)
