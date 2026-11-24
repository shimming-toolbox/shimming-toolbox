# Shimming Toolbox Docker image

This image contains:

- Shimming Toolbox and all its command-line tools (`st_*`)
- FSLeyes with the Shimming Toolbox plugin (graphical interface)
- `prelude` and BET, the optional FSL dependencies used by the toolbox

Spinal Cord Toolbox (SCT) is optional and is **not** included.

The image targets `linux/amd64`.

The examples below use the image tag `shimming-toolbox:latest`. Replace it with the
published image name if you pulled it from a registry.

## Get the image

Pull a published image:

```bash
docker pull <dockerhub-user>/shimming-toolbox:latest
```

Or build it locally from the repository:

```bash
git clone https://github.com/shimming-toolbox/shimming-toolbox.git
cd shimming-toolbox
docker build -t shimming-toolbox:latest .
```

On Apple Silicon, build the `linux/amd64` image and add `--platform linux/amd64` to
all `docker run` commands:

```bash
docker build --platform linux/amd64 -t shimming-toolbox:latest .
```

To share the image without a registry:

```bash
# On the machine that built the image
docker save shimming-toolbox:latest | gzip > shimming-toolbox.tar.gz

# On another machine
gunzip -c shimming-toolbox.tar.gz | docker load
```

To publish it:

```bash
docker tag shimming-toolbox:latest <dockerhub-user>/shimming-toolbox:latest
docker push <dockerhub-user>/shimming-toolbox:latest
```

## Run the graphical interface

The container launches FSLeyes with the Shimming Toolbox panel. Mount a data
directory at `/data` to access your files (the container starts in `/data`).

### Linux

Allow the container to connect to your X server, then run it:

```bash
xhost +local:root
docker run --rm \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD:/data" \
  shimming-toolbox:latest
```

Revoke the permission when you are done:

```bash
xhost -local:root
```

If `$XAUTHORITY` is set, you can avoid `xhost` by sharing the X authority file:

```bash
docker run --rm \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$XAUTHORITY:/root/.Xauthority:ro" \
  -v "$PWD:/data" \
  shimming-toolbox:latest
```

### macOS

Install and start [XQuartz](https://www.xquartz.org/), then enable
**Preferences → Security → Allow connections from network clients**. In a
terminal:

```bash
xhost +
docker run --rm \
  -e DISPLAY=host.docker.internal:0 \
  -v "$PWD:/data" \
  shimming-toolbox:latest
```

### Windows

Install an X server such as [VcXsrv](https://sourceforge.net/projects/vcxsrv/).
Start XLaunch with:

- Multiple windows
- Display number: `0`
- **Disable access control** enabled

Then run:

```powershell
docker run --rm -e DISPLAY=host.docker.internal:0 -v "${PWD}:/data" shimming-toolbox:latest
```

If the Shimming Toolbox panel does not appear, open it from the FSLeyes menu:
**Settings → OrthoView → Shimming Toolbox**.

The image uses Mesa software rendering by default so it works without a GPU. If
you have a configured NVIDIA GPU and the NVIDIA Container Toolkit, add
`--gpus all -e LIBGL_ALWAYS_SOFTWARE=0` to the `docker run` command.

## Run the command-line tools

Override the default GUI command with any Shimming Toolbox command:

```bash
docker run --rm -v "$PWD:/data" shimming-toolbox:latest st_prepare_fieldmap -h
docker run --rm -v "$PWD:/data" shimming-toolbox:latest st_b0shim --help
docker run --rm -v "$PWD:/data" shimming-toolbox:latest st_check_dependencies
```

`st_check_dependencies` reports SCT as missing; this is expected because SCT is
not bundled in this image.

For an interactive shell:

```bash
docker run --rm -it -v "$PWD:/data" shimming-toolbox:latest bash
```
