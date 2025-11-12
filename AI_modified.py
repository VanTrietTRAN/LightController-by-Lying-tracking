import time
import cv2
import tensorflow as tf
import numpy as np
from collections import deque
from statistics import mode
import subprocess
import os
from datetime import datetime
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer, Conv2D

# Enable eager execution
tf.compat.v1.enable_eager_execution()

class SpatialAttention(Layer):
    def __init__(self, **kwargs):
        super(SpatialAttention, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.conv = Conv2D(1, kernel_size=7, padding='same', activation='sigmoid')
        super().build(input_shape)
    
    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        attention_weights = self.conv(concat)
        return inputs * attention_weights

def predict_on_live_video(output_file_path, window_size, model_path, image_height=64, image_width=64, classes_list=[]):
    # Create directory for saving detected posture images
    lyding_images_dir = "lyding_posture_images"
    os.makedirs(lyding_images_dir, exist_ok=True)
    print(f"Using directory: {os.path.abspath(lyding_images_dir)}")

    CONFIDENCE_THRESHOLD = 50
    LYING_DETECTION_DURATION = 10
    frame_counter = 0
    lying_start_time = None
    lying_detection_active = False
    image_captured = False

    # Load the model with custom objects
    try:
        custom_objects = {'SpatialAttention': SpatialAttention}
        model = load_model(model_path, custom_objects=custom_objects)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Initialize deques
    predicted_labels_deque = deque(maxlen=window_size)
    predicted_probs_deque = deque(maxlen=window_size)

    # Set up libcamera command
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
                model_frame = cv2.resize(frame, (image_height, image_width))
                normalized_frame = model_frame / 255.0

                input_tensor = tf.convert_to_tensor(np.expand_dims(normalized_frame, axis=0), dtype=tf.float32)
                predicted_probabilities = model(input_tensor, training=False).numpy()[0]
                predicted_label = np.argmax(predicted_probabilities)

                predicted_labels_deque.append(predicted_label)
                predicted_probs_deque.append(predicted_probabilities)

                # Update this section inside the predict_on_live_video function
                if len(predicted_labels_deque) == window_size:
                    try:
                        # Calculate average probabilities for all classes
                        avg_probabilities = np.mean(np.array(predicted_probs_deque), axis=0)

                        # Sort classes by confidence in descending order
                        sorted_classes = sorted(
                            [(classes_list[i], avg_probabilities[i] * 100) for i in range(len(classes_list))],
                            key=lambda x: x[1],
                            reverse=True
                        )

                        # Display the sorted classes with confidence
                        # Display the sorted classes with confidence
                        for idx, (class_name, confidence) in enumerate(sorted_classes):
                            # Kiểm tra nếu đây là tư thế được vote cao nhất
                            if class_name == sorted_classes[0][0]:  # Tư thế có confidence cao nhất
                                display_text = f"{class_name}: {confidence:.1f}%"
                                cv2.putText(
                                    frame,
                                    display_text,
                                    (10, 30 + (idx * 30)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1.2,  # Phông chữ lớn hơn
                                    (0, 255, 0),  # Màu xanh lá nổi bật
                                    3,
                                    lineType=cv2.LINE_AA
                                )
                            else:
                                display_text = f"{class_name}: {confidence:.1f}%"
                                cv2.putText(
                                    frame,
                                    display_text,
                                    (10, 30 + (idx * 30)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8,
                                    (255, 255, 255),  # Màu trắng thông thường
                                    2,
                                    lineType=cv2.LINE_AA
                                )

                        # Determine the majority vote
                        majority_vote = mode(predicted_labels_deque)
                        predicted_class_name = classes_list[majority_vote]

                        # Check if the top class is "lyding" and process accordingly
                        majority_confidence = avg_probabilities[majority_vote] * 100
                        current_time = time.time()

                        if predicted_class_name == "lyding" and majority_confidence >= CONFIDENCE_THRESHOLD:
                            if not lying_detection_active:
                                lying_start_time = current_time
                                lying_detection_active = True
                                image_captured = False

                            if current_time - lying_start_time >= LYING_DETECTION_DURATION and not image_captured:
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                image_path = os.path.join(
                                    lyding_images_dir,
                                    f"lying_posture_{timestamp}_{majority_confidence:.1f}.jpg"
                                )
                                cv2.imwrite(image_path, frame)
                                image_captured = True
                        else:
                            lying_detection_active = False
                            image_captured = False

                    except Exception as e:
                        print(f"Error processing predictions: {e}")


                cv2.imshow('Activity Recognition', frame)
                video_writer.write(frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    raise KeyboardInterrupt

    except KeyboardInterrupt:
        print("\nStopping capture...")
    finally:
        process.terminate()
        video_writer.release()
        cv2.destroyAllWindows()
        print(f"\nProcessed {frame_counter} frames.")
        print(f"Video saved to: {output_file_path}")
        print(f"Images saved in: {lyding_images_dir}")

if __name__ == "__main__":
    predict_on_live_video(
output_file_path='output_live_prediction.mp4',
        window_size=20,
        model_path="human_activity_recognition_model_2.h5",
        image_height=64,
        image_width=64,
        classes_list=["lyding", "sitting", "standing", "walking"]
    )