from paddleocr import PaddleOCR
import cv2
import time
import logging

print('Loading OCR model...')
ocr = PaddleOCR(lang="ch")
print('OCR model loaded successfully.')

def seconds_to_time(seconds):
    """将秒转换为时:分:秒格式"""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    s = seconds % 60
    return "{:02d}:{:02d}:{:02d}".format(hours, minutes, s)

def ocr_detection(video_path):
    videoCapture = cv2.VideoCapture(video_path)

    logging.disable(logging.DEBUG)   # 关闭DEBUG日志
    logging.disable(logging.WARNING) # 关闭WARNING日志

    fps = videoCapture.get(cv2.CAP_PROP_FPS)
    frames = int(videoCapture.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\nVideo FPS: {fps}, Total frames: {frames}")

    width = int(videoCapture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(videoCapture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video resolution: {width}x{height}")

    for i in range(frames):
        ret, frame = videoCapture.read()
        if not ret:
            break

        # 截取下边缘三分之一区域进行 OCR
        y_start = height * 2 // 3
        subtitle_region = frame[y_start:, 0:width]
        result = ocr.predict(subtitle_region)
        # result = ocr.predict(frame)


        if result and result[0] is not None:
            # print(f'result[0]:{result[0]}')
            # text = " ".join([line[1][0] for line in result[0]]).strip()
            text = " ".join(result[0]['rec_texts'])
            if text != "":  # 有识别结果才记录
                time_sec = int(i / fps)
                print(f"Frame: {i}, Text: {text}")

    videoCapture.release()
    return results_ocr, results_time, results_frame

if __name__ == '__main__':
    start_time = time.time()
    video_path = '/data_vepfs_st_byy/yangyiran/data/datasets/all3/all3_final/02_new_scene-346_scene-0.mp4'
    results_ocr, results_time, results_frame = ocr_detection(video_path)
    
    # print("\n=== All OCR Results ===")
    # for f, t, txt in zip(results_frame, results_time, results_ocr):
    #     print(f"Frame {f}, Text:{txt}")

    end_time = time.time()
    print(f"Total processing time: {end_time - start_time:.2f} seconds")
