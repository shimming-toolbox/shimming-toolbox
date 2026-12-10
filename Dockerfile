# Docker image for Shimming Toolbox and its FSLeyes GUI.
#
# Build:
#   docker build -t shimming-toolbox .
#
# Run the GUI (Linux):
#   xhost +local:root
#   docker run --rm -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix shimming-toolbox
#
# See DOCKER.md for details.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    SHELL=/bin/bash

# System libraries required by FSLeyes/wxPython and Mesa software rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        make \
        bzip2 \
        unzip \
        xvfb \
        x11-utils \
        libgl1 \
        libglu1-mesa \
        libgl1-mesa-dri \
        libglx-mesa0 \
        libegl1 \
        mesa-utils \
        libgtk-3-0t64 \
        libnotify4 \
        libfontconfig1 \
        libfreetype6 \
        libdbus-1-3 \
        libsm6 \
        libice6 \
        libx11-6 \
        libxext6 \
        libxrender1 \
        libxft2 \
        libxi6 \
        libxcursor1 \
        libxrandr2 \
        libxinerama1 \
        libxtst6 \
        libxss1 \
        libasound2t64 \
        libxkbcommon-x11-0 \
        libxcb-xinerama0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xfixes0 \
        libxcb-cursor0 \
    && rm -rf /var/lib/apt/lists/*

# Install Shimming Toolbox and the FSLeyes plugin using the repository installer.
COPY . /opt/shimming-toolbox
WORKDIR /opt/shimming-toolbox
RUN make install \
    && /root/shimming-toolbox/python/bin/mamba clean -afy \
    && rm -rf /root/.cache/pip

ENV PATH="/root/shimming-toolbox/bin:/root/shimming-toolbox/python/bin:${PATH}" \
    ST_DIR="/root/shimming-toolbox" \
    FSLOUTPUTTYPE="NIFTI_GZ"

# Install the optional FSL dependencies used by the toolbox (prelude and BET).
RUN mamba install -y -c https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/ \
        -c conda-forge fsl-bet2 \
    && cd /tmp \
    && st_download_data prelude \
    && install /tmp/prelude/prelude /usr/local/bin/prelude \
    && rm -rf /tmp/prelude \
    && mamba clean -afy \
    && rm -rf /root/.cache/pip

# Launch FSLeyes in the foreground (the installer's shimming-toolbox.sh
# backgrounds it, which would stop the container as soon as the script exits).
RUN printf '#!/usr/bin/env bash\nexec /root/shimming-toolbox/python/bin/fsleyes --showAllPlugins --scene "Shimming Toolbox" "$@"\n' \
        > /usr/local/bin/shimming-toolbox \
    && chmod +x /usr/local/bin/shimming-toolbox

# Use Mesa's software renderer by default so the GUI works without a GPU.
# Override with: -e LIBGL_ALWAYS_SOFTWARE=0
ENV LIBGL_ALWAYS_SOFTWARE="1" \
    GALLIUM_DRIVER="llvmpipe" \
    FSLDIR="/usr/local"

RUN mkdir -p /data
WORKDIR /data

CMD ["shimming-toolbox"]
