"""
Test script for BSNet-T TACHY RT model
Model: 20250728_085213/model_256x416x3_inv-f.tachyrt
Input: 256x416x3 (HxWxC)
Classes: 4 (from bsnet-t.yaml)
"""

import cv2
import numpy as np
import time
import os
import sys

# Add TACHY runtime path
sys.path.append('TACHY-Compiler')

try:
    import tachyrt
    print("✅ TACHY RT imported successfully")
except ImportError as e:
    print("❌ TACHY RT import failed:", e)
    print("Make sure TACHY-Compiler is properly installed")
    sys.exit(1)

class BSNetTTester:
    def __init__(self, model_path):
        self.model_path = model_path
        self.input_shape = (256, 416, 3)  # H, W, C
        self.num_classes = 4
        self.class_names = ["class_0", "class_1", "class_2", "class_3"]
        
        print(f"🚀 Loading BSNet-T model: {model_path}")
        print(f"📐 Input shape: {self.input_shape}")
        print(f"🏷️  Number of classes: {self.num_classes}")
        
        # Load TACHY RT model
        try:
            self.model = tachyrt.load_model(model_path)
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            sys.exit(1)
    
    def preprocess_image(self, image_path):
        """Preprocess image for BSNet-T input"""
        print(f"📸 Loading image: {image_path}")
        
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Failed to load image: {image_path}")
            return None
            
        original_shape = img.shape
        print(f"Original image shape: {original_shape}")
        
        # Resize to model input (256x416)
        img_resized = cv2.resize(img, (416, 256))  # cv2.resize uses (W, H)
        print(f"Resized to: {img_resized.shape}")
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        img_norm = img_rgb.astype(np.float32) / 255.0
        
        # Add batch dimension: (1, 256, 416, 3)
        input_tensor = np.expand_dims(img_norm, axis=0)
        
        print(f"Final input tensor shape: {input_tensor.shape}")
        return input_tensor, original_shape
    
    def run_inference(self, input_tensor, warmup_runs=5, test_runs=10):
        """Run inference and measure performance"""
        print("\n🔥 Warming up model...")
        
        # Warmup runs
        for i in range(warmup_runs):
            try:
                _ = self.model.predict(input_tensor)
                print(f"Warmup {i+1}/{warmup_runs} ✅")
            except Exception as e:
                print(f"Warmup {i+1} failed: {e}")
        
        print(f"\n⚡ Running {test_runs} inference tests...")
        
        # Performance testing
        inference_times = []
        for i in range(test_runs):
            start_time = time.time()
            try:
                outputs = self.model.predict(input_tensor)
                end_time = time.time()
                
                inference_time = (end_time - start_time) * 1000  # ms
                inference_times.append(inference_time)
                print(f"Test {i+1}/{test_runs}: {inference_time:.2f} ms")
                
            except Exception as e:
                print(f"Test {i+1} failed: {e}")
                continue
        
        if inference_times:
            avg_time = np.mean(inference_times)
            min_time = np.min(inference_times)
            max_time = np.max(inference_times)
            
            print(f"\n📊 Performance Results:")
            print(f"Average: {avg_time:.2f} ms")
            print(f"Min: {min_time:.2f} ms")
            print(f"Max: {max_time:.2f} ms")
            print(f"FPS: {1000/avg_time:.1f}")
            
            return outputs, avg_time
        else:
            print("❌ All inference tests failed")
            return None, None
    
    def analyze_outputs(self, outputs):
        """Analyze model outputs"""
        print(f"\n🔍 Analyzing outputs...")
        
        if outputs is None:
            print("❌ No outputs to analyze")
            return
        
        if isinstance(outputs, (list, tuple)):
            print(f"Number of output tensors: {len(outputs)}")
            for i, output in enumerate(outputs):
                if hasattr(output, 'shape'):
                    print(f"Output {i} shape: {output.shape}")
                    print(f"Output {i} dtype: {output.dtype}")
                    print(f"Output {i} range: [{np.min(output):.4f}, {np.max(output):.4f}]")
        else:
            if hasattr(outputs, 'shape'):
                print(f"Output shape: {outputs.shape}")
                print(f"Output dtype: {outputs.dtype}")
                print(f"Output range: [{np.min(outputs):.4f}, {np.max(outputs):.4f}]")

def create_test_image():
    """Create a test image if none exists"""
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.imwrite("test_image.jpg", test_img)
    print("📝 Created test_image.jpg")
    return "test_image.jpg"

def main():
    print("🚀 BSNet-T TACHY RT Model Tester")
    print("=" * 50)
    
    # Model path
    model_path = "20250728_085213/model_256x416x3_inv-f.tachyrt"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Available files in 20250728_085213/:")
        if os.path.exists("20250728_085213/"):
            for file in os.listdir("20250728_085213/"):
                print(f"  📄 {file}")
        sys.exit(1)
    
    # Initialize tester
    tester = BSNetTTester(model_path)
    
    # Find test image
    test_images = ["test_image.jpg", "sample.jpg", "demo.jpg"]
    image_path = None
    
    for img in test_images:
        if os.path.exists(img):
            image_path = img
            break
    
    if image_path is None:
        print("📝 No test image found, creating one...")
        image_path = create_test_image()
    
    # Preprocess image
    input_tensor, original_shape = tester.preprocess_image(image_path)
    if input_tensor is None:
        sys.exit(1)
    
    # Run inference
    outputs, avg_time = tester.run_inference(input_tensor)
    
    # Analyze outputs
    tester.analyze_outputs(outputs)
    
    print(f"\n🎯 BSNet-T Model Test Complete!")
    print(f"Model: {model_path}")
    print(f"Input: {tester.input_shape}")
    print(f"Performance: {avg_time:.2f} ms average")
    print(f"Ready for Raspberry Pi deployment! 🥧")

if __name__ == "__main__":
    main()