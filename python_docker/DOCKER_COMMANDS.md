# Docker commands: inspect and copy files

Use `sudo` before Docker commands if your account does not yet have access to
`/var/run/docker.sock`. Replace `<container>` below with a container ID or
name from `docker ps`.

## List containers

```bash
# Show containers that are currently running.
sudo docker ps

# Show running and stopped containers.
sudo docker ps -a
```

## Open a shell and inspect files

For a running container, open a Bash shell inside it:

```bash
# Replace <container> with the ID or name shown by docker ps.
sudo docker exec -it <container> bash
```

Then inspect the container filesystem:

```bash
# Show the current directory.
pwd

# List files in the current directory, including sizes and hidden files.
ls -lah

# List the mounted project and model checkpoint.
ls -lah /workspace
```

Type `exit` to leave the shell.

To start a temporary shell in the Python image and mount the current Ubuntu
project directory at `/workspace`:

```bash
# Run an interactive shell instead of the image's default Python command.
sudo docker run --rm -it --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  --entrypoint bash \
  vit-python:2.4.1-cu121
```

Files in the current Ubuntu directory will appear under `/workspace` inside
the container. Changes there are also visible on the host.

## Copy files with `docker cp`

Copy a checkpoint from Ubuntu into a container that still exists:

```bash
# Copy the host checkpoint into the container's project directory.
sudo docker cp ./vit_cifar10.pth <container>:/workspace/vit_cifar10.pth
```

Copy a file from the container back to Ubuntu:

```bash
# Save the container's checkpoint into the current host directory.
sudo docker cp <container>:/workspace/vit_cifar10.pth ./vit_cifar10.pth
```

Copy a whole host directory into the container:

```bash
# Copy the host data directory to /workspace/data inside the container.
sudo docker cp ./data <container>:/workspace/data
```

Copy a directory from the container to Ubuntu:

```bash
# Copy /workspace/data from the container into the current host directory.
sudo docker cp <container>:/workspace/data ./data
```

`docker cp` works with running and stopped containers, but the container must
still exist. A container started with `--rm` is deleted when it exits.

## Prefer a bind mount for files you need throughout a run

A bind mount shares a host directory with the container, so copying is not
needed. For this project, mounting the repository makes `train.py`, `test.py`,
`api.py`, `data/`, and `vit_cifar10.pth` visible inside `/workspace`:

```bash
# Share this Ubuntu project directory with the container at /workspace.
sudo docker run --rm --gpus all \
  -v "$PWD:/workspace" \
  -w /workspace \
  vit-python:2.4.1-cu121 train.py
```

The model checkpoint and dataset written under `/workspace` persist in the
Ubuntu project directory after the container exits.
