#!/usr/bin/env bash
# Run on the EC2 host as root after copying this directory's two broker files.
# No Docker socket is exposed to a web container. Only production's existing
# /settings mount contains the private, root-only broker socket.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd)"
install -d -m 700 /opt/track2-app/settings/ppe-pipeline-track2-test
install -m 700 "$source_dir/dev_web_control.py" /opt/track2-app/dev_web_control.py
install -m 644 "$source_dir/track2-dev-web-control.service" /etc/systemd/system/track2-dev-web-control.service
systemctl daemon-reload
systemctl enable track2-dev-web-control.service
systemctl restart track2-dev-web-control.service
systemctl is-active track2-dev-web-control.service
