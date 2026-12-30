"""Send concurrent image requests to the Docker Nginx load balancer."""
# Parse command-line options and run requests in a thread pool.
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import requests


def send_request(url: str, image_path: Path, request_number: int):
    # Start a timer so this client reports full upload-plus-response latency.
    started = perf_counter()
    # Reopen the file for each thread so concurrent requests have independent streams.
    with image_path.open("rb") as image_file:
        # Upload the image as multipart form data using the API's expected `file` field.
        response = requests.post(
            url,
            files={"file": (image_path.name, image_file)},
            timeout=90,
        )
    # Include network transfer, server queueing, inference, and response transfer.
    elapsed_ms = (perf_counter() - started) * 1000
    return request_number, response, elapsed_ms


def main():
    # Configure the image path, request count, concurrency, and load-balancer URL.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Image file to upload")
    parser.add_argument("--count", type=int, default=8, help="Number of requests to send")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent client threads")
    parser.add_argument("--url", default="http://localhost:8000/predict")
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"image file not found: {args.image}")
    if args.count < 1 or args.workers < 1:
        parser.error("--count and --workers must both be at least 1")

    # Submit all requests; workers send them concurrently to the Nginx endpoint.
    print(f"Sending {args.count} requests with {args.workers} client threads to {args.url}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(send_request, args.url, args.image, number)
            for number in range(1, args.count + 1)
        ]
        # Print each result as soon as that request completes.
        for future in as_completed(futures):
            number, response, elapsed_ms = future.result()
            print(f"Request {number}: HTTP {response.status_code}, round-trip {elapsed_ms:.1f} ms")
            print(response.text)


if __name__ == "__main__":
    main()
