"""
Smart Contract Vulnerability Analysis - Detailed Report
Analyzes a single smart contract using the trained Random Forest model
and provides detailed vulnerability insights
"""

import os
import pandas as pd
import joblib
import re
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings

warnings.filterwarnings('ignore')

# Set UTF-8 encoding for console output on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Define paths
MODEL_PATH = 'models/best_model_random_forest.joblib'
DATASET_PATH = 'dataset/SC_4label.csv'
CONTRACT_PATH = r'h:\unlabedled Dataset\smartbugs-wild\contracts\0x00a0b00aebeb2f3be5aa5dcb6301b61ab4001e42.sol'

# Vulnerability type mapping
VULN_MAPPING = {
    '/content/drive/My Drive/SC_Dataset/reentrancy (RE)/': 'Reentrancy (RE)',
    '/content/drive/My Drive/SC_Dataset/dangerous delegatecall (DE)/': 'Dangerous Delegatecall (DE)',
    '/content/drive/My Drive/SC_Dataset/integer overflow (OF)/': 'Integer Overflow (OF)',
    '/content/drive/My Drive/SC_Dataset/timestamp dependency (TP)/': 'Timestamp Dependency (TP)',
}

# Vulnerability descriptions and risk indicators
VULN_DESCRIPTIONS = {
    'Reentrancy (RE)': {
        'description': 'A function can be called again before it finishes execution',
        'risk_level': 'CRITICAL',
        'indicators': [
            'call.value()',
            '.send(',
            '.transfer(',
            'external calls before state updates',
            'recursive calls',
            'contract calls',
        ]
    },
    'Dangerous Delegatecall (DE)': {
        'description': 'Unsafe use of delegatecall can allow arbitrary code execution',
        'risk_level': 'CRITICAL',
        'indicators': [
            'delegatecall',
            'callcode',
            'dynamic function selector',
            'unchecked external input',
        ]
    },
    'Integer Overflow (OF)': {
        'description': 'Integer arithmetic can overflow/underflow leading to unexpected behavior',
        'risk_level': 'HIGH',
        'indicators': [
            'uint256 arithmetic',
            'addition without checks',
            'subtraction without checks',
            'multiplication without overflow protection',
            'balance updates',
        ]
    },
    'Timestamp Dependency (TP)': {
        'description': 'Contract logic depends on block.timestamp which can be manipulated',
        'risk_level': 'MEDIUM',
        'indicators': [
            'block.timestamp',
            'now',
            'time-based conditions',
            'deadline checks',
        ]
    }
}

def remove_comments(code):
    """Remove single-line (//) and multi-line (/* */) comments"""
    code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
    code = re.sub(r'//.*', '', code)
    return code

def clean_code(code):
    """Clean and normalize code"""
    code = remove_comments(code)
    code = code.lower()
    return code

def scan_for_indicators(code, vuln_type):
    """Scan code for vulnerability indicators"""
    indicators_found = []
    code_lower = code.lower()
    
    if vuln_type in VULN_DESCRIPTIONS:
        for indicator in VULN_DESCRIPTIONS[vuln_type]['indicators']:
            if indicator.lower() in code_lower:
                indicators_found.append(indicator)
    
    return indicators_found

def analyze_contract(contract_path):
    """Analyze a single contract"""
    
    print("=" * 80)
    print("SMART CONTRACT VULNERABILITY ANALYSIS - DETAILED REPORT")
    print("=" * 80)
    
    # Load the trained model
    print("\n[1] Loading ML Model and Data")
    print("-" * 80)
    try:
        model = joblib.load(MODEL_PATH)
        print("[OK] Random Forest Model loaded")
    except FileNotFoundError:
        print("[ERROR] Model not found at " + MODEL_PATH)
        return
    
    # Load training data
    try:
        df = pd.read_csv(DATASET_PATH)
        df = df[df['code'].notnull() & (df['code'].str.strip() != '')]
        df = df.drop_duplicates(subset=['code'])
        df['code_nocomment'] = df['code'].apply(remove_comments)
        df['code_clean'] = df['code_nocomment'].str.lower()
        print("[OK] Training dataset loaded: " + str(len(df)) + " records")
    except FileNotFoundError:
        print("[ERROR] Dataset not found")
        return
    
    # Initialize vectorizer
    vectorizer = TfidfVectorizer(max_features=5000, token_pattern=r'\b\w+\b')
    vectorizer.fit(df['code_clean'])
    print("[OK] TF-IDF vectorizer initialized")
    
    # Read contract
    print("\n[2] Reading Contract")
    print("-" * 80)
    try:
        with open(contract_path, 'r', encoding='utf-8', errors='ignore') as f:
            contract_code = f.read()
        print("[OK] Contract loaded from: " + contract_path)
        print("     File size: " + str(len(contract_code)) + " characters")
        print("     Lines: " + str(contract_code.count('\\n') + 1))
    except Exception as e:
        print("[ERROR] Failed to read contract: " + str(e))
        return
    
    # Clean code
    contract_clean = clean_code(contract_code)
    
    # Vectorize
    print("\n[3] Feature Extraction")
    print("-" * 80)
    X = vectorizer.transform([contract_clean])
    print("[OK] Code vectorized into 5000 features")
    
    # Make prediction
    print("\n[4] ML Model Prediction")
    print("-" * 80)
    prediction = model.predict(X)[0]
    prediction_probs = model.predict_proba(X)[0]
    
    # Map prediction
    vuln_type = VULN_MAPPING.get(prediction, str(prediction))
    
    # Get top vulnerability by probability
    vuln_types_list = list(VULN_MAPPING.values())
    top_idx = prediction_probs.argmax()
    top_vuln = vuln_types_list[top_idx]
    top_prob = prediction_probs[top_idx]
    
    print("[OK] PRIMARY VULNERABILITY: " + top_vuln + " ({:.1f}%)".format(top_prob * 100))
    print("     Model prediction: " + vuln_type)
    
    # Print probabilities
    print("\n[5] Vulnerability Classification Probabilities")
    print("-" * 80)
    vuln_types_list = list(VULN_MAPPING.values())
    for i, prob in enumerate(prediction_probs):
        if i < len(vuln_types_list):
            label = vuln_types_list[i]
            bar_length = int(prob * 40)
            bar = "[" + "=" * bar_length + " " * (40 - bar_length) + "]"
            marker = " <<< TOP RISK" if i == top_idx else ""
            print("  {:<35} {:>6.2%}  {}{}".format(label, prob, bar, marker))
    
    # Scan for vulnerability indicators
    print("\n[6] Vulnerability Indicators Analysis")
    print("-" * 80)
    
    for vuln_type in vuln_types_list:
        indicators = scan_for_indicators(contract_code, vuln_type)
        if indicators:
            print("\n  {}: [FOUND {} INDICATORS]".format(vuln_type, len(indicators)))
            for indicator in indicators:
                # Count occurrences
                count = contract_code.lower().count(indicator.lower())
                print("    * {} (found {} times)".format(indicator, count))
        else:
            print("\n  {}: [NO INDICATORS DETECTED]".format(vuln_type))
    
    # Code analysis
    print("\n[7] Code Pattern Analysis")
    print("-" * 80)
    
    # Extract key information
    has_fallback = 'function ()' in contract_code or 'function()' in contract_code
    has_external_calls = 'call(' in contract_code or '.send(' in contract_code or '.transfer(' in contract_code
    has_delegatecall = 'delegatecall' in contract_code.lower()
    has_arithmetic = 'uint' in contract_code and ('+' in contract_code or '-' in contract_code or '*' in contract_code)
    has_timestamp = 'now' in contract_code or 'block.timestamp' in contract_code
    
    print("  [PATTERNS DETECTED]")
    if has_fallback:
        print("    * Fallback function present")
    if has_external_calls:
        print("    * External contract calls detected")
    if has_delegatecall:
        print("    * Delegatecall usage detected")
    if has_arithmetic:
        print("    * Arithmetic operations on state variables")
    if has_timestamp:
        print("    * Time-dependent logic detected")
    
    # Extract contracts and functions
    contracts = re.findall(r'contract\s+(\w+)', contract_code)
    functions = re.findall(r'function\s+(\w+)\s*\(', contract_code)
    
    print("\n  [CODE STRUCTURE]")
    print("    * Contracts defined: " + str(len(set(contracts))))
    if contracts:
        for c in list(set(contracts))[:5]:
            print("      - " + c)
    print("    * Functions defined: " + str(len(set(functions))))
    
    # Security recommendations
    print("\n[8] Security Recommendations")
    print("-" * 80)
    
    if top_vuln == 'Reentrancy (RE)':
        print("  REENTRANCY VULNERABILITIES:")
        print("    1. Use Checks-Effects-Interactions pattern")
        print("    2. Update state variables before external calls")
        print("    3. Use mutex/reentrancy guards")
        print("    4. Consider using SafeERC20 for transfers")
    elif top_vuln == 'Dangerous Delegatecall (DE)':
        print("  DELEGATECALL VULNERABILITIES:")
        print("    1. Validate function selector before delegatecall")
        print("    2. Use whitelist for delegatecall targets")
        print("    3. Ensure caller authorization")
        print("    4. Document delegatecall usage clearly")
    elif top_vuln == 'Integer Overflow (OF)':
        print("  INTEGER OVERFLOW VULNERABILITIES:")
        print("    1. Use SafeMath library for arithmetic")
        print("    2. Add overflow/underflow checks")
        print("    3. Use Solidity 0.8+ for built-in overflow protection")
        print("    4. Validate input parameters")
    elif top_vuln == 'Timestamp Dependency (TP)':
        print("  TIMESTAMP DEPENDENCY VULNERABILITIES:")
        print("    1. Avoid using block.timestamp for critical logic")
        print("    2. Add time buffers for sensitive operations")
        print("    3. Use block numbers instead of timestamps when possible")
        print("    4. Assume timestamp can be manipulated by miners")
    
    # Get vulnerability info
    vuln_info = VULN_DESCRIPTIONS.get(top_vuln, {})
    print("\n  Risk Level: " + vuln_info.get('risk_level', 'UNKNOWN'))
    print("  Description: " + vuln_info.get('description', 'N/A'))
    
    # Overall assessment
    print("\n[9] Overall Security Assessment")
    print("-" * 80)
    
    confidence = top_prob * 100
    top_risk_level = vuln_info.get('risk_level', 'UNKNOWN')
    
    print("  Predicted Vulnerability: " + top_vuln)
    print("  Model Confidence: {:.1f}%".format(confidence))
    print("  Risk Level: " + top_risk_level)
    
    if confidence < 30:
        print("  Assessment: WEAK SIGNAL - Low confidence, review manually")
    elif confidence < 50:
        print("  Assessment: MODERATE CONFIDENCE - Manual review recommended")
    elif confidence < 70:
        print("  Assessment: MEDIUM-HIGH CONFIDENCE - Likely vulnerable")
    else:
        print("  Assessment: HIGH CONFIDENCE - Vulnerability likely present")
    
    print("\n" + "=" * 80)
    print("Analysis complete! Review recommendations above.")
    print("=" * 80)

# Main execution
if __name__ == '__main__':
    analyze_contract(CONTRACT_PATH)
