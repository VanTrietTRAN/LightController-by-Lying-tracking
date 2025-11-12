import cv2
import tensorflow as tf
import numpy as np
from collections import deque
from statistics import mode
import subprocess
import time
import os
from datetime import datetime

def predict_on_live_video(output_file_path, window_size, model_path, image_height=64, image_width=64, classes_list=[]):
    # Create directory for lyding posture images with full permissions
    lyding_images_dir = "lyding_posture_images"
    try:
        if not os.path.exists(lyding_images_dir):
            os.makedirs(lyding_images_dir, mode=0o777)
            print(f"Created directory: {lyding_images_dir}")
        print(f"Using directory: {os.path.abspath(lyding_images_dir)}")
    except Exception as e:
        print(f"Error creating directory: {e}")
        return

    # Track the last time we saved an image
    last_save_time = 0
    CONFIDENCE_THRESHOLD = 50   # Reduced to 50%
    lyding_DETECTION_DURATION = 10  # thời gian phát hiện ngồi liên tục (giây)
    lyding_start_time = None
    lyding_detection_active = False
    image_captured = False
    
    # Counter for debugging
    frame_counter = 0
    lyding_detections = 0

    # Load the trained model
    try:
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Initialize deques
    predicted_labels_deque = deque(maxlen=window_size)
    predicted_probs_deque = deque(maxlen=window_size)

    # Set up libcamera
    libcamera_command = [
        "libcamera-vid",
        "-t", "0",
        "--width", "640",
        "--height", "480",
        "--framerate", "30",
        "--inline",
        "--codec", "mjpeg",
        "-o", "-"
    ]

    # Create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_file_path, fourcc, 30.0, (640, 480))
    
    if not video_writer.isOpened():
        print("Cannot open VideoWriter.")
        return

    process = subprocess.Popen(libcamera_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)
    frame_buffer = b''
    
    print("Starting video capture. Press 'q' to quit.")
    print(f"Will save lyding images when confidence > {CONFIDENCE_THRESHOLD}%")
    
    try:
        while True:
            data = process.stdout.read1(4096)
            if not data:
                break
                
            frame_buffer += data
            
            start_marker = frame_buffer.find(b'\xff\xd8')
            end_marker = frame_buffer.find(b'\xff\xd9')
            
            if start_marker != -1 and end_marker != -1 and end_marker > start_marker:
                frame_data = frame_buffer[start_marker:end_marker + 2]
                frame_buffer = frame_buffer[end_marker + 2:]
                
                frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
                
                if frame is None:
                    continue
                
                frame_counter += 1
                
                # Resize for model input
                model_frame = cv2.resize(frame, (image_height, image_width))
                normalized_frame = model_frame / 255.0

                # Predict
                predicted_probabilities = model.predict(np.expand_dims(normalized_frame, axis=0), verbose=0)[0]
                predicted_label = np.argmax(predicted_probabilities)
                
                predicted_labels_deque.append(predicted_label)
                predicted_probs_deque.append(predicted_probabilities)

                if len(predicted_labels_deque) == window_size:
                    try:
                        majority_vote = mode(predicted_labels_deque)
                        predicted_class_name = classes_list[majority_vote]
                        avg_probabilities = np.mean(np.array(predicted_probs_deque), axis=0)
                        
                        
                        
                        majority_confidence = avg_probabilities[majority_vote] * 100

                        # Display current class and confidence
                        display_text = f"{predicted_class_name} ({majority_confidence:.1f}%)"
                        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                  1, (0, 0, 255), 2)
                        
                        
                        # Check for lyding posture
                        current_time = time.time()
                        if predicted_class_name == "lyding" and majority_confidence >= CONFIDENCE_THRESHOLD:
#                             Neu bat dau phat hien tu the ngoi, bat dau dem time
                            if lyding_start_time is None:
                                lyding_start_time = current_time
                                lyding_detection_active = True
                                image_captured = False
                            
                            elapsed_time = current_time - lyding_start_time

                            if elapsed_time >= lyding_DETECTION_DURATION and not image_captured:
                                lyding_detections += 1
                                height, width = frame.shape[:2]
                                crop_margin_top = int(height * 0.2)
                                crop_margin_bottom = int(height * 0.8)
                                crop_margin_left = int(width * 0.2)
                                crop_margin_right = int(width * 0.8)
                                
                                cropped_frame = frame[crop_margin_top:crop_margin_bottom, 
                                                    crop_margin_left:crop_margin_right]
                                
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                image_filename = os.path.join(lyding_images_dir, 
                                                            f"lyding_posture_{timestamp}_{majority_confidence:.1f}.jpg")
                                
                                try:
                                    cv2.imwrite(image_filename, cropped_frame)
                                    print(f"\nSaved image: {image_filename}")
                                    image_captured = True
                                except Exception as e:
                                    print(f"\nError saving image: {e}")
                                    
                                cv2.rectangle(frame, 
                                              (crop_margin_left, crop_margin_top), 
                                              (crop_margin_right, crop_margin_bottom), 
                                              (0, 255, 0), 2)
                        else:
                            # Reset the lyding detection if it's interrupted for less than 10 seconds
                            if lyding_detection_active and elapsed_time < lyding_DETECTION_DURATION:
                                lyding_start_time = None
                                lyding_detection_active = False
                                image_captured = False 
                                
                        # Display all class confidences
                        for idx, class_name in enumerate(classes_list):
                            confidence = avg_probabilities[idx] * 100
                            position_y = 60 + idx * 30  # Adjust vertical position for each label
                            confidence_text = f"{class_name}: {confidence:.1f}%"
                            cv2.putText(frame, confidence_text, (10, position_y), cv2.FONT_HERSHEY_SIMPLEX, 
                                        0.6, (255, 255, 255), 2)

                    except Exception as e:
                        print(f"\nError in processing: {e}")

                # Show frame
                cv2.imshow('Live Video Prediction', frame)
                video_writer.write(frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n\nStopping recognition process...")
                    break

    except KeyboardInterrupt:
        print("\nStopping the camera...")
    finally:
        process.terminate()
        video_writer.release()
        cv2.destroyAllWindows()
        print("\nFinal Statistics:")
        print(f"Total frames processed: {frame_counter}")
        print(f"Total lyding postures detected: {lyding_detections}")
        print(f"Video saved to: {output_file_path}")
        print(f"Images saved in: {os.path.abspath(lyding_images_dir)}")

# Example usage:
if __name__ == "__main__":
    output_video_file_path = 'output_live_prediction.mp4'
    predict_on_live_video(
        output_file_path=output_video_file_path,
        window_size=20,
        model_path="Model___Date_Time_2024_11_09__14_38_48___Loss_0.3858994245529175___Accuracy_0.9571874737739563.h5",
        image_height=64,
        image_width=64,
        classes_list=["sitting", "standing", "lyding", "lyding"]
    )

