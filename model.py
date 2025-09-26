import numpy as np

class SportPredictorMLP:
    """
    SportPredictor MLP Neural Network Model
    
    Architecture: 14 inputs -> 5 hidden (tanh) -> 1 output (exponential)
    Based on PMML specification from STATISTICA Automated Neural Networks
    """
    
    def __init__(self):
        # Input normalization parameters (from PMML NormContinuous)
        self.input_shifts = np.array([
            -1.50863213811421,   # Body_height_avg
            -1.50000000000000,   # Sitting_height_avg
            0.711902072951812,   # Maturity Offset (years)
            -2.65276564453156,   # Age @ PHV
            -0.226912928759894,  # BODY MASS [kg]
            -0.805500982318271,  # CALENDAR AGE (years)
            -0.249795249795250,  # SJ_AVG
            -0.188507835566659,  # CMJ_avg
            -0.780821917808219,  # BEST 5M
            -0.934557979334099,  # BEST 10M
            -1.02429149797571,   # BEST15M
            -1.01961496549219,   # BEST 20M
            -0.887653264898774,  # BEST 25M
            -0.868473672517218   # BEST 30M
        ])
        
        self.input_scales = np.array([
            0.0132802124833997,  # Body_height_avg
            0.0248756218905473,  # Sitting_height_avg
            0.125259968281821,   # Maturity Offset (years)
            0.227509520883295,   # Age @ PHV
            0.0131926121372032,  # BODY MASS [kg]
            0.119515389652914,   # CALENDAR AGE (years)
            0.0245700245700246,  # SJ_AVG
            0.0227117874176698,  # CMJ_avg
            0.856164383561644,   # BEST 5M
            0.574052812858783,   # BEST 10M
            0.449842555105713,   # BEST15M
            0.363240101707229,   # BEST 20M
            0.285143997718848,   # BEST 25M
            0.222172850477672    # BEST 30M
        ])
        
        # Hidden layer weights (14 inputs x 5 hidden neurons)
        self.hidden_weights = np.array([
            # Neuron 14 (bias: -0.881495765481477)
            [0.147541498657784, -0.160652229349669, 1.46057167438456, 0.673644721699773,
             -0.133163845724112, -0.723766249161645, -0.0792647411257587, -0.0465261217943859,
             0.164537639247776, -0.134932836563129, -0.146609785530636, 0.0821530249312279,
             -0.0709172828852226, 1.56867666429954],
            
            # Neuron 15 (bias: 0.541972790050175)
            [0.93408958288764, 0.265780650974734, 1.74870510654121, 1.29799109885283,
             1.287720950426, 1.95287339949171, -2.37855872379835, -3.55118109355919,
             0.945006080837609, 0.136502871018416, 0.434791107892186, 1.25941354818076,
             0.666310487215832, 3.03470909385556],
            
            # Neuron 16 (bias: 3.33642828142272)
            [0.688014738685062, 0.949827317420343, -1.87654699467636, -0.00390707318278710,
             -0.579737276404655, -1.87992187774121, -0.401149717523647, -0.391263357054011,
             1.86831559239261, -0.923809750142670, -1.04368296894734, -0.138754836041704,
             -0.0837580319960046, -0.908329307549228],
            
            # Neuron 17 (bias: 13.7477631181968)
            [1.60127264769997, -0.441002421728696, -3.19496364347615, -0.462205440864987,
             0.413117918854912, -9.80023820402354, 0.164409483544001, -0.417640282925262,
             0.438614745585732, 1.23135689754780, -1.08286644723873, -3.35342739427810,
             -8.34206297410760, -14.8857301031243],
            
            # Neuron 18 (bias: 7.20189537010297)
            [1.41389195466985, -0.144191994919047, -2.73006288082549, -0.643504316441587,
             0.0179381757210599, -4.15565294342854, -0.238101642670409, -0.275994968729546,
             0.969585121219667, 1.38168926945820, -3.00787628379538, -3.61635463242001,
             -0.0807355889976659, -9.07214894769129]
        ])
        
        # Hidden layer biases
        self.hidden_biases = np.array([
            -0.881495765481477,  # Neuron 14
            0.541972790050175,   # Neuron 15
            3.33642828142272,    # Neuron 16
            13.7477631181968,    # Neuron 17
            7.20189537010297     # Neuron 18
        ])
        
        # Output layer weights (5 hidden neurons -> 1 output)
        self.output_weights = np.array([
            2.43096434581376,    # From neuron 14
            0.125803254692259,   # From neuron 15
            -0.304407078558259,  # From neuron 16
            1.87330451345791,    # From neuron 17
            -1.70627501105922    # From neuron 18
        ])
        
        # Output layer bias
        self.output_bias = -1.64362603556387
        
        # Output denormalization parameters
        self.output_shift = -1.43139218448552
        self.output_scale = 0.377178441234656
        
        # Original data ranges for reference
        self.input_min = np.array([113.6, 60.3, -5.683397, 11.660020, 17.2, 6.739726, 
                                  10.166667, 8.3, 0.912, 1.628, 2.277, 2.807, 3.113, 3.909])
        self.input_max = np.array([188.9, 100.5, 2.3, 16.055441, 93.0, 15.106849,
                                  50.866667, 52.33, 2.08, 3.37, 4.5, 5.56, 6.62, 8.41])
        self.output_min = 3.795
        self.output_max = 6.446265
    
    def normalize_inputs(self, inputs):
        """
        Normalize inputs using PMML NormContinuous parameters
        Formula: normalized = (input + shift) * scale
        """
        inputs_array = np.array(inputs)
        return (inputs_array + self.input_shifts) * self.input_scales
    
    def denormalize_output(self, normalized_output):
        """
        Denormalize output using PMML NormContinuous parameters
        Formula: output = (normalized + shift) / scale
        """
        return (normalized_output + self.output_shift) / self.output_scale
    
    def predict(self, features):
        """
        Forward pass through the neural network
        
        Args:
            features: List of 14 float values representing input features
            
        Returns:
            float: Prediction value (denormalized)
        """
        if len(features) != 14:
            raise ValueError(f"Expected 14 features, got {len(features)}")
        
        # Step 1: Normalize inputs
        normalized_inputs = self.normalize_inputs(features)
        
        # Step 2: Hidden layer computation
        # Linear transformation: W * x + b
        hidden_linear = np.dot(self.hidden_weights, normalized_inputs) + self.hidden_biases
        
        # Activation function: tanh
        hidden_output = np.tanh(hidden_linear)
        
        # Step 3: Output layer computation
        # Linear transformation: W * h + b
        output_linear = np.dot(self.output_weights, hidden_output) + self.output_bias
        
        # Activation function: exponential
        output_activated = np.exp(output_linear)
        
        # Step 4: Denormalize output
        final_prediction = self.denormalize_output(output_activated)
        
        return float(final_prediction)
    
    def get_model_info(self):
        """
        Return information about the model architecture
        """
        return {
            "model_name": "SportPredictor MLP",
            "architecture": "14-5-1",
            "input_features": 14,
            "hidden_neurons": 5,
            "output_neurons": 1,
            "hidden_activation": "tanh",
            "output_activation": "exponential",
            "source": "PMML from STATISTICA",
            "prediction_range": f"{self.output_min} - {self.output_max}"
        }
