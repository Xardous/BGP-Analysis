BGP Failure Prediction using IPMininet & Machine Learning

A machine learning system that predicts Border Gateway Protocol (BGP) failures in simulated network environments using IPMininet. Achieves 96% accuracy in detecting network failures before they cascade into major outages.

Border Gateway Protocol (BGP) is the routing protocol that powers the internet's backbone. BGP failures can result in catastrophic outages affecting millions of users, as demonstrated by major incidents such as Facebook's 6-hour outage in October 2021. This project demonstrates that machine learning can effectively predict BGP failures before they occur, providing network operators with critical early warning time to implement preventive measures.Key Capabilities
Simulates realistic multi-AS BGP networks using IPMininet
Implements comprehensive failure injection framework
Collects real-time BGP telemetry and network performance metrics
Trains and evaluates multiple machine learning classifiers
Achieves production-grade prediction accuracy (96%)

System Dependencies

-- Linux
# Update package repositories
sudo apt-get update

# Install Mininet network emulator
sudo apt-get install -y mininet

# Install Open vSwitch
sudo apt-get install -y openvswitch-switch

# Install FRRouting for BGP protocol implementation
sudo apt-get install -y frrouting

# Install Python development tools
sudo apt-get install -y python3-pip python3-dev

--Environment Setup

# Clone the repository
git clone https://github.com/Xardous/BGP-Analysis
cd BGP-Analysis

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install Python dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify IPMininet installation
python3 -c "import ipmininet; print(f'IPMininet version: {ipmininet.__version__}')"

# Verify scikit-learn installation
python3 -c "import sklearn; print(f'scikit-learn version: {sklearn.__version__}')"

# Test Mininet (requires sudo)
sudo mn --test pingall


--Usage
# Execute with preserved environment variables
sudo -E python3 bgp_prediction_ipmininet.py

--Troubleshooting:
# Set environment variables
export TERM=dumb
export NO_COLOR=1

# Execute with environment preservation
sudo -E python3 bgp_prediction_ipmininet.py

