#!/bin/bash

# Fast-Training Deep RL Drone Simulator - Environment Setup
# Optimized for RTX 4060 / Apple Silicon

echo "Setting up RL Drone Training Environment..."

# Create conda environment with Python 3.10
conda create -n drones python=3.10 -y

# Activate environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate drones

# Upgrade pip
pip install --upgrade pip

# Clone gym-pybullet-drones repository
if [ ! -d "gym-pybullet-drones" ]; then
    echo "Cloning gym-pybullet-drones..."
    git clone https://github.com/utiasDSL/gym-pybullet-drones.git
fi

# Install gym-pybullet-drones
cd gym-pybullet-drones
pip install -e .
cd ..

# Install additional dependencies
pip install -r requirements.txt

echo "Environment setup complete!"
echo "Activate with: conda activate drones"
