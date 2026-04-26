"""
Validation Test Script
======================

This script validates that the model predictions are consistent
between direct backend testing and frontend API calls.

Tests:
1. Load model and make direct predictions
2. Make API calls to verify same predictions
3. Compare class mappings
4. Test known vulnerable contracts

Usage:
    python scripts/python/validate_system.py
"""

import sys
import json
import requests
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# API Configuration
API_URL = "http://localhost:8001/api/analyze"

# 4 Vulnerability Classes (must match training)
VULNERABILITY_CLASSES = {
    0: "Reentrancy",
    1: "Integer Overflow",
    2: "Timestamp Dependency",
    3: "Dangerous Delegatecall"
}


# Test contracts with known vulnerabilities
TEST_CONTRACTS = {
    "Reentrancy": '''
pragma solidity ^0.4.24;

contract VulnerableBank {
    mapping(address => uint256) public balances;
    
    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }
    
    function withdraw() public {
        uint256 amount = balances[msg.sender];
        // Vulnerable: External call before state update
        (bool success,) = msg.sender.call.value(amount)("");
        require(success);
        balances[msg.sender] = 0;  // State updated AFTER call
    }
}
''',
    "Integer Overflow": '''
pragma solidity ^0.4.24;

contract VulnerableToken {
    mapping(address => uint256) public balances;
    
    function transfer(address to, uint256 amount) public {
        // Vulnerable: No overflow check
        balances[msg.sender] -= amount;  // Can underflow
        balances[to] += amount;          // Can overflow
    }
    
    function batchTransfer(address[] receivers, uint256 amount) public {
        // Vulnerable: totalAmount can overflow
        uint256 totalAmount = amount * receivers.length;
        require(balances[msg.sender] >= totalAmount);
        balances[msg.sender] -= totalAmount;
        for (uint i = 0; i < receivers.length; i++) {
            balances[receivers[i]] += amount;
        }
    }
}
''',
    "Timestamp Dependency": '''
pragma solidity ^0.4.24;

contract VulnerableLottery {
    address public lastWinner;
    uint256 public prize;
    
    function play() public payable {
        require(msg.value >= 1 ether);
        prize += msg.value;
        
        // Vulnerable: block.timestamp can be manipulated by miners
        if (block.timestamp % 2 == 0) {
            lastWinner = msg.sender;
            msg.sender.transfer(prize);
            prize = 0;
        }
    }
    
    function checkTime() public view returns (bool) {
        // Vulnerable: using now (alias for block.timestamp)
        return now > 1234567890;
    }
}
''',
    "Dangerous Delegatecall": '''
pragma solidity ^0.4.24;

contract VulnerableWallet {
    address public owner;
    
    function() external payable {
        // Vulnerable: delegatecall to user-provided address
        address target = msg.sender;
        target.delegatecall(msg.data);
    }
    
    function executeLibrary(address library, bytes data) public {
        // Vulnerable: delegatecall can modify storage
        library.delegatecall(data);
    }
}
'''
}


def test_backend_direct():
    """Test model directly (bypassing API)."""
    print("\n" + "=" * 70)
    print("TEST 1: Direct Backend Prediction")
    print("=" * 70)
    
    try:
        from backend.model.infer import VulnerabilityInference
        
        # Create inference engine
        inference = VulnerabilityInference(enable_active_learning=False)
        
        print(f"\nClass mapping in inference engine:")
        for idx, name in inference.CLASS_NAMES.items():
            print(f"  {idx}: {name}")
        
        print("\nDirect predictions:")
        results = {}
        for expected_class, code in TEST_CONTRACTS.items():
            prediction = inference.predict(code)
            predicted_label = prediction["predicted_label"]
            confidence = prediction["confidence"]
            
            is_correct = predicted_label == expected_class
            status = "✓" if is_correct else "✗"
            
            results[expected_class] = {
                "predicted": predicted_label,
                "confidence": confidence,
                "correct": is_correct
            }
            
            print(f"  {status} {expected_class}: Predicted '{predicted_label}' ({confidence*100:.1f}%)")
        
        correct_count = sum(1 for r in results.values() if r["correct"])
        print(f"\nDirect accuracy: {correct_count}/{len(results)}")
        
        return results
        
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def test_api_predictions():
    """Test predictions through API."""
    print("\n" + "=" * 70)
    print("TEST 2: API Predictions (Frontend Path)")
    print("=" * 70)
    
    results = {}
    try:
        for expected_class, code in TEST_CONTRACTS.items():
            response = requests.post(
                API_URL,
                json={
                    "contract_code": code,
                    "semi_supervised": True,
                    "active_learning": False
                },
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                
                predicted_label = data.get("label", "Unknown")
                confidence = data.get("confidence", 0)
                prediction_idx = data.get("prediction", -1)
                
                is_correct = predicted_label == expected_class
                status = "✓" if is_correct else "✗"
                
                results[expected_class] = {
                    "prediction_idx": prediction_idx,
                    "predicted": predicted_label,
                    "confidence": confidence,
                    "correct": is_correct
                }
                
                print(f"  {status} {expected_class}: Predicted '{predicted_label}' (idx={prediction_idx}, {confidence*100:.1f}%)")
            else:
                print(f"  ✗ {expected_class}: API error {response.status_code}")
                results[expected_class] = {"error": response.status_code}
        
        correct_count = sum(1 for r in results.values() if r.get("correct", False))
        print(f"\nAPI accuracy: {correct_count}/{len(results)}")
        
        return results
        
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to API. Is the backend running?")
        print("Start with: python -m uvicorn main:app --host 0.0.0.0 --port 8001")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None


def compare_results(direct_results, api_results):
    """Compare direct vs API results."""
    print("\n" + "=" * 70)
    print("TEST 3: Comparison (Direct vs API)")
    print("=" * 70)
    
    if not direct_results or not api_results:
        print("Cannot compare - missing results")
        return
    
    all_match = True
    for expected_class in TEST_CONTRACTS.keys():
        direct = direct_results.get(expected_class, {})
        api = api_results.get(expected_class, {})
        
        direct_pred = direct.get("predicted", "N/A")
        api_pred = api.get("predicted", "N/A")
        
        matches = direct_pred == api_pred
        status = "✓" if matches else "✗"
        
        if not matches:
            all_match = False
        
        print(f"  {status} {expected_class}:")
        print(f"      Direct: '{direct_pred}'")
        print(f"      API:    '{api_pred}'")
    
    print("\n" + "-" * 50)
    if all_match:
        print("✓ SUCCESS: Direct and API predictions match!")
    else:
        print("✗ MISMATCH: Direct and API predictions differ!")
        print("\nPossible causes:")
        print("1. Different model loaded")
        print("2. Preprocessing differences")
        print("3. Class label mapping inconsistency")


def test_class_mapping():
    """Verify class mapping is consistent."""
    print("\n" + "=" * 70)
    print("TEST 4: Class Mapping Verification")
    print("=" * 70)
    
    try:
        from backend.model.infer import VulnerabilityInference
        from backend.data_preprocessing import VULNERABILITY_CLASSES as PREPROCESS_CLASSES
        from backend.model.assbert_model import ASSBertClassifier
        
        infer_classes = VulnerabilityInference.CLASS_NAMES
        model_classes = ASSBertClassifier.VULNERABILITY_CLASSES
        
        print("\nInference module classes:")
        for idx, name in sorted(infer_classes.items()):
            print(f"  {idx}: {name}")
        
        print("\nPreprocessing module classes:")
        for idx, name in sorted(PREPROCESS_CLASSES.items()):
            print(f"  {idx}: {name}")
        
        print("\nModel classes:")
        for idx, name in sorted(model_classes.items()):
            print(f"  {idx}: {name}")
        
        # Check consistency
        all_same = (infer_classes == PREPROCESS_CLASSES == model_classes)
        
        if all_same:
            print("\n✓ All class mappings are consistent!")
        else:
            print("\n✗ Class mappings are INCONSISTENT!")
            print("This will cause prediction mismatches!")
        
        return all_same
        
    except Exception as e:
        print(f"ERROR: {e}")
        return False


def main():
    print("=" * 70)
    print("SMART CONTRACT VULNERABILITY DETECTION SYSTEM VALIDATION")
    print("=" * 70)
    print("\nThis script validates the consistency between:")
    print("  - Direct model predictions (backend)")
    print("  - API predictions (frontend path)")
    
    # Test 1: Direct backend
    direct_results = test_backend_direct()
    
    # Test 2: API predictions
    api_results = test_api_predictions()
    
    # Test 3: Compare
    compare_results(direct_results, api_results)
    
    # Test 4: Class mapping
    test_class_mapping()
    
    print("\n" + "=" * 70)
    print("VALIDATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
