# Python interface for OpenCV, a computer-vision library
import cv2

# Retrieve video and audio from supported websites
import yt_dlp
from pathlib import Path
from yt_dlp.utils import download_range_func

DOWNLOAD_PATH = Path ("/Users/harutaotaki/Desktop/llm-clg-eval/data/videos")
IMAGE_PATH = Path ("/Users/harutaotaki/Desktop/llm-clg-eval/data/images")

# read URLs, define video segments to process 
video_segments = [
    {
        "url": "https://www.youtube.com/watch?v=_E4jvaos-sM",
        "segments": [
            {"start": 3 * 60 + 26, "end": 3 * 60 + 32},
            {"start": 5 * 60 + 9,  "end": 5 * 60 + 14},
            {"start": 6 * 60 + 23, "end": 6 * 60 + 29},
            {"start": 24 * 60 + 27, "end": 24 * 60 + 33},
            {"start": 30 * 60 + 8, "end": 30 * 60 + 13},
        ],
    },
    {
        "url": "https://www.youtube.com/watch?v=Hw8Njip0E_o",
        "segments": [
            {"start": 48, "end": 53},
        ],
    },
]

def download_segment(
    url: str,
    start_seconds: float,
    end_seconds: float,
    segment_index: int,
    ):
    # retrieve metadata without downloading to use YouTube video ID in output filename
    metadata_options = {
        "quiet": True,
        # do not download an entire playlist when the URL contain playlist-related query parameters
        "noplaylist": True,
    }

    # download videos and move to the videos/ directory 
    # creates a downloader 
    with yt_dlp.YoutubeDL(metadata_options) as metadata_ydl:
        # downloads the video and returns metadata
        info = metadata_ydl.extract_info(
            url,
            download=False,
        )

    video_id = info["id"]

    segment_name = (
        f"{video_id}_"
        f"segment_{segment_index:02d}_"
        f"{int(start_seconds)}s_{int(end_seconds)}s"
    )

    output_template = str(DOWNLOAD_PATH / f"{segment_name}.%(ext)s")

    download_options = {
        # filename should be the YouTube video ID
        "outtmpl": output_template,

        # prefer a video and audio combination mergable into an MP4 file.
        "format": (
            "bestvideo[ext=mp4]+bestaudio[ext=m4a]"
            "/best[ext=mp4]"
            "/best"
        ),

        "merge_output_format": "mp4",
        "noplaylist": True,

        # The range is represented as (start, end).
        "download_ranges": download_range_func(
            [],
            [(start_seconds, end_seconds)],
        ),

        # Improve accuracy at the cut boundaries.
        "force_keyframes_at_cuts": True,

        # Replace an existing segment if the script is rerun.
        "overwrites": True,
    }

    print(
        f"\nDownloading {video_id}: "
        f"{start_seconds}s–{end_seconds}s"
    )

    with yt_dlp.YoutubeDL(download_options) as ydl:
        ydl.download([url])

    expected_path = DOWNLOAD_PATH / f"{segment_name}.mp4"

    if not expected_path.exists():
        raise FileNotFoundError(
            f"Downloaded video was not found: {expected_path.name}"
        )
    return expected_path

def extract_frames(
    video_path: Path,
    output_directory: Path,
    # save one frame every second
    output_fps: float = 1.0,
    # first five seconds
    duration: float = 5.0,
) -> int:
    # configure openCV to read frames
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"OpenCV could not open: {video_path}"
        )

    # get video metadata
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    downsample_rate = source_fps/output_fps

    print(f"\nProcessing: {video_path.name}")
    print(f"Number of frames: {source_frame_count}")
    print(f"Source FPS: {source_fps:.2f}")
    print(f"Duration: {duration:.2f} seconds")
    
    # number of source frames between saved images.
    frame_interval = max(1, round(source_fps / output_fps),)

    # stop after the selected processing duration.
    maximum_frames = min(source_frame_count, round(duration * source_fps),)

    frame_count = 0.0
    image_count = 0

    while frame_count < maximum_frames:
        # capture.set(cv2.CAP_PROP_POS_MSEC,target_time * 1000,)
        # Capture frame-by-frame
        success, image = capture.read()

        if not success:
            print(f"Could not read frame")
            break

        if frame_count % frame_interval == 0:
            timestamp = frame_count / source_fps
            image_name = (f"frame_{image_count:06d}_"f"t{timestamp:.2f}s.jpg")
            image_path = output_directory / image_name
            # write frames to disk, reading it as an image array 
            written = cv2.imwrite(str(image_path),image,)

            if not written:
                capture.release()
                raise RuntimeError(f"Could not save image: {image_path}")

            print(f"Saved {image_path.name}")

            image_count += 1
        frame_count += 1

    capture.release()
    return image_count

def main(): 

    downloaded_segments: list[Path] = []
    predownloaded_videos = DOWNLOAD_PATH.glob("*.mp4")

    downloaded_segments += predownloaded_videos
    for video in video_segments:
        for segment_index, segment in enumerate(
            video["segments"],
            start=1,
        ):
            segment_path = download_segment(
                url=video["url"],
                start_seconds=segment["start"],
                end_seconds=segment["end"],
                segment_index=segment_index,
            )

            downloaded_segments.append(segment_path)

            print(
                f"Downloaded segment to: {segment_path}"
            )

    for segment_path in downloaded_segments:
        output_directory = (
            IMAGE_PATH / segment_path.stem
        )
        output_directory.mkdir(parents=True, exist_ok=True)

        saved_count = extract_frames(
            video_path=segment_path,
            output_directory=output_directory,
            output_fps=1.0,
        )

        print(
            f"Saved {saved_count} images to "
            f"{output_directory}"
        )

if __name__ == "__main__":
    main()