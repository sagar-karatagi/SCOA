import numpy as np

class FuzzyRoboticArm:
    def __init__(self):
        # Define rule base matrix
        # Rows: Distance (VN, NR, FR, VF)
        # Cols: Angle (LT, AL, AA, AR, RT)
        # LT → Large Turn Left
        # AL → A Little Left
        # AA → Ahead / No Turn
        # AR → A Little Right
        # RT → Large Turn Right
        self.rule_base = [
            ['RT', 'AR', 'AA', 'AL', 'LT'],  # VN - Very Near
            ['RT', 'AR', 'AA', 'AL', 'LT'],  # NR - Near
            ['AR', 'AR', 'AA', 'AL', 'AL'],  # FR - Far
            ['AA', 'AA', 'AA', 'AA', 'AA']   # VF - Very Far
        ]
        
        self.distance_labels = ['VN', 'NR', 'FR', 'VF']
        self.angle_labels = ['LT', 'AL', 'AA', 'AR', 'RT']
        self.output_labels = ['LT', 'AL', 'AA', 'AR', 'RT']
    
    # Membership Functions for Distance (0 to 2 meters)
    def mf_distance(self, d):
        memberships = {}
        memberships['VN'] = max(0, min(1, (0.6 - d) / 0.6)) if d <= 0.6 else 0
        memberships['NR'] = max(0, min((d - 0.3) / 0.3, (1.2 - d) / 0.6)) if 0.3 <= d <= 1.2 else 0
        memberships['FR'] = max(0, min((d - 0.8) / 0.4, (1.8 - d) / 0.6)) if 0.8 <= d <= 1.8 else 0
        memberships['VF'] = max(0, min((d - 1.4) / 0.6, 1)) if d >= 1.4 else 0
        return memberships
    
    # Membership Functions for Angle (-90 to 90 degrees)
    def mf_angle(self, theta):
        memberships = {}
        memberships['LT'] = max(0, min(1, (-30 - theta) / 60)) if theta <= -30 else 0
        memberships['AL'] = max(0, min((theta + 90) / 60, (0 - theta) / 30)) if -90 <= theta <= 0 else 0
        memberships['AA'] = max(0, min((theta + 30) / 30, (30 - theta) / 30)) if -30 <= theta <= 30 else 0
        memberships['AR'] = max(0, min((theta - 0) / 30, (90 - theta) / 60)) if 0 <= theta <= 90 else 0
        memberships['RT'] = max(0, min((theta - 30) / 60, 1)) if theta >= 30 else 0
        return memberships
    
    # Membership Functions for Output Delta (-90 to 90 degrees)
    def mf_output(self, delta):
        memberships = {}
        memberships['LT'] = max(0, min(1, (-30 - delta) / 60)) if delta <= -30 else 0
        memberships['AL'] = max(0, min((delta + 90) / 60, (0 - delta) / 30)) if -90 <= delta <= 0 else 0
        memberships['AA'] = max(0, min((delta + 30) / 30, (30 - delta) / 30)) if -30 <= delta <= 30 else 0
        memberships['AR'] = max(0, min((delta - 0) / 30, (90 - delta) / 60)) if 0 <= delta <= 90 else 0
        memberships['RT'] = max(0, min((delta - 30) / 60, 1)) if delta >= 30 else 0
        return memberships
    
    def apply_rules(self, distance, angle, threshold=0.1):
        """Apply fuzzy rules using Mamdani approach"""
        
        # Fuzzification
        dist_mf = self.mf_distance(distance)
        angle_mf = self.mf_angle(angle)
        
        print(f"\n{'='*60}")
        print(f"INPUT: Distance = {distance:.2f}m, Angle = {angle:.2f}°")
        print(f"{'='*60}")
        
        print(f"\nFuzzification:")
        print(f"Distance memberships: {', '.join([f'{k}={v:.3f}' for k, v in dist_mf.items() if v > 0])}")
        print(f"Angle memberships: {', '.join([f'{k}={v:.3f}' for k, v in angle_mf.items() if v > 0])}")
        
        # Rule Evaluation
        activated_rules = []
        print(f"\n{'='*60}")
        print(f"Activated Rules (threshold = {threshold}):")
        print(f"{'='*60}")
        
        for i, dist_label in enumerate(self.distance_labels):
            for j, angle_label in enumerate(self.angle_labels):
                strength = min(dist_mf[dist_label], angle_mf[angle_label])
                
                if strength > threshold:
                    output_label = self.rule_base[i][j]
                    activated_rules.append({
                        'distance': dist_label,
                        'angle': angle_label,
                        'output': output_label,
                        'strength': strength
                    })
                    print(f"IF Distance={dist_label} AND Angle={angle_label} THEN Output={output_label} [strength={strength:.3f}]")
        
        if not activated_rules:
            print("No rules activated above threshold!")
            return 0
        
        # Aggregation and Defuzzification using Centroid Method
        output_range = np.linspace(-90, 90, 1000)
        aggregated_output = np.zeros_like(output_range)
        
        for rule in activated_rules:
            output_mf_vals = np.array([self.mf_output(delta)[rule['output']] for delta in output_range])
            clipped_mf = np.minimum(output_mf_vals, rule['strength'])
            aggregated_output = np.maximum(aggregated_output, clipped_mf)
        
        # Centroid defuzzification
        numerator = np.sum(aggregated_output * output_range)
        denominator = np.sum(aggregated_output)
        
        crisp_output = numerator / denominator if denominator != 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Defuzzification (Centroid Method):")
        print(f"CRISP OUTPUT = {crisp_output:.2f}°")
        print(f"{'='*60}")
        
        return crisp_output


# Run some tests
if __name__ == "__main__":
    fuzzy_arm = FuzzyRoboticArm()
    
    test_cases = [
        (0.4, -45),
        (1.0, 0),
        (1.5, 60),
        (0.5, 30),
        (1.8, -20),
    ]
    
    print("="*60)
    print("FUZZY LOGIC ROBOTIC ARM CONTROLLER - MAMDANI APPROACH")
    print("="*60)
    
    for i, (dist, ang) in enumerate(test_cases, 1):
        print(f"\n\n{'#'*60}")
        print(f"TEST CASE {i}")
        print(f"{'#'*60}")
        
        crisp_output = fuzzy_arm.apply_rules(dist, ang)
        
        print(f"\nRECOMMENDED ARM DIRECTION CHANGE: {crisp_output:.2f}°")
        print(f"Interpretation: ", end="")
        if crisp_output < -30:
            print("Turn LEFT significantly")
        elif -30 <= crisp_output < -10:
            print("Turn LEFT slightly")
        elif -10 <= crisp_output <= 10:
            print("Continue AHEAD")
        elif 10 < crisp_output <= 30:
            print("Turn RIGHT slightly")
        else:
            print("Turn RIGHT significantly")
    
    # Try your own values
    print(f"\n\n{'='*60}")
    print("Want to try your own values? Go ahead!")
    print(f"{'='*60}")
    
    dist = float(input("\nDistance (0-2 meters): "))
    ang = float(input("Angle (-90 to 90 degrees): "))
    
    crisp_output = fuzzy_arm.apply_rules(dist, ang)
    print(f"\nRECOMMENDED ARM DIRECTION CHANGE: {crisp_output:.2f}°")