# Insider-threat-prevention-
In today’s digital world, insider threats from employees, contractors, or partners pose serious risks, often harder to detect than external attacks. This project uses behavior analytics, DLP, RBAC, and blockchain audit trails to prevent misuse, inspired by cases like Tesla’s 2018 insider breach.

#arx_chain_insider_threat_prevention.py
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from datetime import datetime, time
import hashlib
import json
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
class Config:
    """Configuration settings for the ARX-CHAIN system"""
    MODEL_PATH = "arx_chain_model.joblib"
    SCALER_PATH = "arx_chain_scaler.joblib"
    DATA_PATH = "supply_chain_user_activity.csv"
    BLOCKCHAIN_LOG = "supply_chain_audit_trail.json"
    
    # Normal working hours (9 AM to 6 PM)
    WORK_START_TIME = time(9, 0)
    WORK_END_TIME = time(18, 0)

# ==================== BLOCKCHAIN AUDIT TRAIL ====================
class BlockchainAuditTrail:
    """Simple blockchain implementation for immutable audit logs"""
    
    def __init__(self):
        self.chain = []
        self.create_block(proof=1, previous_hash='0', data={"type": "GENESIS_BLOCK"})
    
    def create_block(self, proof, previous_hash, data):
        """Create a new block in the blockchain"""
        block = {
            'index': len(self.chain) + 1,
            'timestamp': str(datetime.now()),
            'proof': proof,
            'previous_hash': previous_hash,
            'data': data
        }
        self.chain.append(block)
        return block
    
    def get_previous_block(self):
        """Get the previous block in the chain"""
        return self.chain[-1]
    
    def hash_block(self, block):
        """Hash a block using SHA-256"""
        encoded_block = json.dumps(block, sort_keys=True).encode()
        return hashlib.sha256(encoded_block).hexdigest()
    
    def proof_of_work(self, previous_proof):
        """Simple proof of work algorithm"""
        new_proof = 1
        check_proof = False
        
        while check_proof is False:
            hash_operation = hashlib.sha256(
                str(new_proof**2 - previous_proof**2).encode()).hexdigest()
            if hash_operation[:4] == '0000':
                check_proof = True
            else:
                new_proof += 1
                
        return new_proof
    
    def add_audit_event(self, event_type, user_id, description, severity="INFO"):
        """Add a new audit event to the blockchain"""
        previous_block = self.get_previous_block()
        previous_proof = previous_block['proof']
        proof = self.proof_of_work(previous_proof)
        previous_hash = self.hash_block(previous_block)
        
        event_data = {
            "type": event_type,
            "user_id": user_id,
            "description": description,
            "severity": severity,
            "timestamp": str(datetime.now())
        }
        
        block = self.create_block(proof, previous_hash, event_data)
        return block

# ==================== DATA GENERATION ====================
def generate_supply_chain_data(num_samples=1000):
    """Generate synthetic supply chain user activity data"""
    np.random.seed(42)
    
    departments = ['Procurement', 'Logistics', 'Inventory', 'Shipping', 'Finance', 'IT']
    roles = ['Manager', 'Analyst', 'Clerk', 'Specialist']
    
    data = {
        'user_id': np.arange(1, num_samples + 1),
        'department': np.random.choice(departments, num_samples),
        'role': np.random.choice(roles, num_samples),
        'login_time': np.random.normal(13, 3, num_samples).clip(0, 23),  # Mean at 1 PM
        'data_accessed_mb': np.random.exponential(10, num_samples),  # Data access volume
        'sensitive_files_accessed': np.random.poisson(2, num_samples),  # Sensitive files
        'access_attempts_outside_hours': np.random.choice([0, 1], size=num_samples, p=[0.9, 0.1]),
        'failed_login_attempts': np.random.poisson(0.1, num_samples),
        'supplier_data_access': np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.7, 0.2, 0.08, 0.02]),
        'financial_data_access': np.random.choice([0, 1], size=num_samples, p=[0.8, 0.2]),
    }
    
    df = pd.DataFrame(data)
    
    # Introduce known anomalies (insider threats)
    anomaly_indices = [10, 50, 200, 500, 600, 750, 900]
    df.loc[anomaly_indices, 'login_time'] = np.random.randint(0, 5, len(anomaly_indices))  # Very early logins
    df.loc[anomaly_indices, 'data_accessed_mb'] = np.random.uniform(100, 1000, len(anomaly_indices))  # Large data access
    df.loc[anomaly_indices, 'sensitive_files_accessed'] = np.random.randint(5, 20, len(anomaly_indices))  # Many sensitive files
    df.loc[anomaly_indices, 'access_attempts_outside_hours'] = 1  # Access outside hours
    df.loc[anomaly_indices, 'failed_login_attempts'] = np.random.randint(3, 10, len(anomaly_indices))  # Failed logins
    df.loc[anomaly_indices, 'supplier_data_access'] = np.random.randint(5, 15, len(anomaly_indices))  # Excessive supplier data access
    df.loc[anomaly_indices, 'financial_data_access'] = 1  # Access to financial data
    
    df.to_csv(Config.DATA_PATH, index=False)
    print(f"Generated {num_samples} samples of supply chain user activity data")
    return df

# ==================== MACHINE LEARNING MODEL ====================
def train_anomaly_detection_model():
    """Train the anomaly detection model for insider threats"""
    print("Generating supply chain activity data...")
    data = generate_supply_chain_data()
    
    # Features for the model
    features = [
        'login_time', 'data_accessed_mb', 'sensitive_files_accessed', 
        'access_attempts_outside_hours', 'failed_login_attempts',
        'supplier_data_access', 'financial_data_access'
    ]
    
    X = data[features]
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train the Isolation Forest model
    print("Training Isolation Forest model for anomaly detection...")
    model = IsolationForest(n_estimators=150, contamination=0.07, random_state=42)
    model.fit(X_scaled)
    
    # Predict anomalies
    predictions = model.predict(X_scaled)
    data['anomaly_score'] = model.decision_function(X_scaled)
    data['is_anomaly'] = predictions
    data['is_anomaly'] = data['is_anomaly'].map({1: 'Normal', -1: 'Anomaly'})
    
    # Save the model and scaler
    import joblib
    joblib.dump(model, Config.MODEL_PATH)
    joblib.dump(scaler, Config.SCALER_PATH)
    
    print("Model training completed and saved")
    return model, scaler, data

# ==================== ANOMALY DETECTION SERVICE ====================
class AnomalyDetector:
    """AI-powered behavior analytics for insider threat detection"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.audit_trail = BlockchainAuditTrail()
        self.load_model()
    
    def load_model(self):
        """Load the pre-trained model and scaler"""
        try:
            import joblib
            self.model = joblib.load(Config.MODEL_PATH)
            self.scaler = joblib.load(Config.SCALER_PATH)
            print("Anomaly detection model loaded successfully")
        except FileNotFoundError:
            print("Model not found. Training a new model...")
            self.model, self.scaler, _ = train_anomaly_detection_model()
    
    def check_for_anomaly(self, user_activity):
        """
        Check user activity for anomalous behavior indicative of insider threats
        """
        features = [
            'login_time', 'data_accessed_mb', 'sensitive_files_accessed', 
            'access_attempts_outside_hours', 'failed_login_attempts',
            'supplier_data_access', 'financial_data_access'
        ]
        
        input_data = [user_activity[feature] for feature in features]
        input_scaled = self.scaler.transform([input_data])
        
        anomaly_score = self.model.decision_function(input_scaled)[0]
        prediction = self.model.predict(input_scaled)[0]
        is_anomaly = (prediction == -1)
        
        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": float(anomaly_score),
            "message": "ALERT: Potential insider threat detected!" if is_anomaly else "Activity normal"
        }
    
    def log_audit_event(self, event_type, user_id, description, severity="INFO"):
        """Log an event to the blockchain audit trail"""
        return self.audit_trail.add_audit_event(event_type, user_id, description, severity)

# ==================== DATA LOSS PREVENTION ENGINE ====================
class DLPEngine:
    """Data Loss Prevention engine for supply chain data protection"""
    
    def __init__(self):
        self.sensitive_keywords = [
            'confidential', 'secret', 'password', 'salary', 'ssn', 
            'credit card', 'bank account', 'supplier contract', 'pricing',
            'cost structure', 'trade secret', 'proprietary'
        ]
        
        self.sensitive_file_patterns = [
            r'\bcontract\b', r'\binvoice\b', r'\bpricing\b', r'\bbudget\b',
            r'\bfinancial\b', r'\bsalary\b', r'\bconfidential\b'
        ]
    
    def scan_content(self, content, file_name=""):
        """Scan content for sensitive information"""
        alerts = []
        content_lower = content.lower()
        
        # Check for sensitive keywords
        for keyword in self.sensitive_keywords:
            if keyword in content_lower:
                alerts.append(f"Sensitive keyword '{keyword}' detected")
        
        # Check file name for sensitive patterns
        for pattern in self.sensitive_file_patterns:
            if re.search(pattern, file_name, re.IGNORECASE):
                alerts.append(f"Sensitive file pattern '{pattern}' detected in filename")
        
        return alerts
    
    def check_data_transfer(self, user_id, data_size, destination):
        """Check if data transfer is suspicious"""
        alerts = []
        
        # Large data transfer
        if data_size > 100:  # More than 100MB
            alerts.append(f"Large data transfer detected: {data_size}MB")
        
        # External transfers
        external_destinations = ['gmail.com', 'yahoo.com', 'hotmail.com', 'personal']
        if any(ext in destination.lower() for ext in external_destinations):
            alerts.append(f"Data transfer to external destination: {destination}")
        
        return alerts

# ==================== ACCESS CONTROL SYSTEM ====================
class AccessControlSystem:
    """Role-Based and Time-Based Access Control for supply chain data"""
    
    def __init__(self):
        # Define roles and permissions for supply chain departments
        self.roles = {
            'Procurement': ['supplier_data', 'pricing', 'contracts', 'inventory_levels'],
            'Logistics': ['shipping_schedules', 'transportation_costs', 'delivery_status'],
            'Inventory': ['stock_levels', 'warehouse_locations', 'inventory_turnover'],
            'Shipping': ['customer_addresses', 'shipping_manifest', 'delivery_routes'],
            'Finance': ['financial_reports', 'cost_data', 'budgets', 'salaries'],
            'IT': ['system_configurations', 'user_accounts', 'access_logs']
        }
        
        # Define sensitive data resources
        self.sensitive_resources = {
            'financial_reports': 'Finance',
            'salaries': 'Finance',
            'supplier_contracts': 'Procurement',
            'customer_database': 'Shipping',
            'system_configurations': 'IT'
        }
    
    def check_access(self, user_department, user_role, resource, access_time=None):
        """Check if a user has access to a resource"""
        # Check role-based access
        if resource in self.sensitive_resources:
            allowed_department = self.sensitive_resources[resource]
            if user_department != allowed_department:
                return False, f"Access denied. {resource} is restricted to {allowed_department} department"
        
        # Check time-based access for sensitive resources
        if access_time and resource in self.sensitive_resources:
            current_time = access_time.time() if isinstance(access_time, datetime) else access_time
            if not (Config.WORK_START_TIME <= current_time <= Config.WORK_END_TIME):
                return False, f"Access denied. {resource} can only be accessed during work hours"
        
        # Check department permissions
        if user_department in self.roles and resource in self.roles[user_department]:
            return True, "Access granted"
        
        return False, "Access denied. You don't have permission to access this resource"

# ==================== MAIN APPLICATION ====================
class ArxChainSystem:
    """Main ARX-CHAIN Insider Threat Prevention System"""
    
    def __init__(self):
        self.detector = AnomalyDetector()
        self.dlp_engine = DLPEngine()
        self.access_control = AccessControlSystem()
        print("ARX-CHAIN System Initialized")
    
    def monitor_user_activity(self, user_id, department, role, activity_data):
        """Monitor user activity for insider threats"""
        print(f"\nMonitoring user {user_id} ({department}, {role})...")
        
        # 1. Check for behavioral anomalies
        anomaly_result = self.detector.check_for_anomaly(activity_data)
        print(f"Anomaly Detection: {anomaly_result['message']} (Score: {anomaly_result['anomaly_score']:.3f})")
        
        # 2. Log to blockchain if anomaly detected
        if anomaly_result['is_anomaly']:
            self.detector.log_audit_event(
                "ANOMALY_DETECTED", 
                user_id, 
                f"Anomalous behavior detected: {activity_data}",
                "HIGH"
            )
        
        return anomaly_result
    
    def check_data_access(self, user_id, department, role, resource, access_time=None):
        """Check if a user should have access to a resource"""
        print(f"\nAccess control check for user {user_id} requesting {resource}...")
        
        access_granted, message = self.access_control.check_access(department, role, resource, access_time)
        print(f"Access Control: {message}")
        
        # Log access attempt to blockchain
        self.detector.log_audit_event(
            "ACCESS_ATTEMPT",
            user_id,
            f"Access attempt to {resource}: {message}",
            "MEDIUM" if not access_granted else "LOW"
        )
        
        return access_granted, message
    
    def scan_for_data_leaks(self, content, file_name="", user_id=""):
        """Scan content for potential data leaks"""
        print(f"\nScanning content for data leaks...")
        
        alerts = self.dlp_engine.scan_content(content, file_name)
        if alerts:
            for alert in alerts:
                print(f"DLP Alert: {alert}")
                # Log to blockchain
                self.detector.log_audit_event(
                    "DLP_ALERT",
                    user_id,
                    f"Data leak potential: {alert}",
                    "HIGH"
                )
        else:
            print("DLP Check: No sensitive content detected")
        
        return alerts

# ==================== DEMONSTRATION ====================
def demonstrate_arx_chain():
    """Demonstrate the ARX-CHAIN system functionality"""
    print("=" * 70)
    print("ARX-CHAIN INSIDER THREAT PREVENTION SYSTEM")
    print("=" * 70)
    print("MSME IDEA HACKATHON 5.0 - SMART AND SUSTAINABLE MSMEs")
    print("Team ARX-CHAIN: Insider Threat Prevention in Supply Chains")
    print("=" * 70)
    
    # Initialize the system
    print("\nInitializing ARX-CHAIN System Components...")
    arx_system = ArxChainSystem()
    
    # Test case 1: Normal user activity
    print("\n" + "=" * 50)
    print("TEST CASE 1: Normal User Activity")
    print("=" * 50)
    
    normal_activity = {
        'login_time': 14,  # 2 PM
        'data_accessed_mb': 15.5,
        'sensitive_files_accessed': 2,
        'access_attempts_outside_hours': 0,
        'failed_login_attempts': 0,
        'supplier_data_access': 1,
        'financial_data_access': 0
    }
    
    arx_system.monitor_user_activity(101, "Procurement", "Manager", normal_activity)
    
    # Test case 2: Potential insider threat
    print("\n" + "=" * 50)
    print("TEST CASE 2: Potential Insider Threat")
    print("=" * 50)
    
    suspicious_activity = {
        'login_time': 2,  # 2 AM
        'data_accessed_mb': 450.0,  # Large data transfer
        'sensitive_files_accessed': 12,  # Many sensitive files
        'access_attempts_outside_hours': 1,  # Outside working hours
        'failed_login_attempts': 3,  # Multiple failed logins
        'supplier_data_access': 8,  # Excessive supplier data access
        'financial_data_access': 1  # Accessing financial data
    }
    
    arx_system.monitor_user_activity(102, "Logistics", "Analyst", suspicious_activity)
    
    # Test case 3: Access control check
    print("\n" + "=" * 50)
    print("TEST CASE 3: Role-Based Access Control")
    print("=" * 50)
    
    # Finance manager accessing financial reports (should be allowed)
    arx_system.check_data_access(201, "Finance", "Manager", "financial_reports", datetime.now().time())
    
    # Logistics employee trying to access financial reports (should be denied)
    arx_system.check_data_access(202, "Logistics", "Clerk", "financial_reports", datetime.now().time())
    
    # Test case 4: Data Loss Prevention
    print("\n" + "=" * 50)
    print("TEST CASE 4: Data Loss Prevention")
    print("=" * 50)
    
    # Test with non-sensitive content
    normal_content = "This is a regular supply chain status report for Q3."
    arx_system.scan_for_data_leaks(normal_content, "Q3_Report.pdf", 301)
    
    # Test with sensitive content
    sensitive_content = "Confidential supplier contracts and pricing information for strategic partners."
    arx_system.scan_for_data_leaks(sensitive_content, "Supplier_Contracts.docx", 302)
    
    # Display blockchain audit trail
    print("\n" + "=" * 50)
    print("BLOCKCHAIN AUDIT TRAIL (Last 5 entries)")
    print("=" * 50)
    
    # Display the last 5 audit entries
    for i, block in enumerate(arx_system.detector.audit_trail.chain[-5:]):
        print(f"Block {block['index']} - {block['timestamp']}")
        print(f"Event: {block['data']['type']} - {block['data']['description']}")
        print(f"Severity: {block['data']['severity']}")
        print("-" * 40)
    
    print("\n" + "=" * 70)
    print("ARX-CHAIN DEMONSTRATION COMPLETED")
    print("=" * 70)
    print("Key Features Demonstrated:")
    print("✓ AI-Powered Behavior Analytics")
    print("✓ Real-time Anomaly Detection")
    print("✓ Role-Based Access Control (RBAC)")
    print("✓ Time-Based Access Restrictions")
    print("✓ Data Loss Prevention (DLP)")
    print("✓ Blockchain Audit Trail")
    print("✓ Supply Chain Specific Protection")
    print("=" * 70)

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    # Import required libraries
    try:
        import re
        demonstrate_arx_chain()
    except ImportError as e:
        print(f"Missing required library: {e}")
        print("Please install required libraries: pandas, numpy, scikit-learn")
