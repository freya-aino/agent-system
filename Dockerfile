# One image, both services. They share the whole workspace, so two images would be
# two copies of the same build for the sake of two different entrypoints.
#
# The base image tag matches rust-toolchain.toml, which is the same pin CI uses: an
# image built on a different compiler is a different artifact. `rustup` would honour
# the file anyway, but then the build would download a toolchain on every cache miss.
FROM rust:1.98-bookworm AS build
WORKDIR /src

# The manifests first, so a source change does not re-resolve the dependency graph.
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN cargo build --release --locked -p agent-s1 -p agent-s2 -p agent-seeds

# The management interface, built here rather than on the host.
#
# It used to be the devenv's job and the image served whatever `web/dist` happened
# to hold — which on a fresh clone is nothing, because `dist/` is gitignored. So
# `docker compose up` brought up a stack whose UI was the page explaining how to
# build the UI. The node version is the one devenv pins.
FROM node:22-bookworm-slim AS web
WORKDIR /web
# The lockfile is committed, so `npm ci` installs the resolved tree rather than
# re-resolving it: a build that resolves differently is a different artifact.
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM debian:bookworm-slim AS runtime
# ca-certificates for outbound HTTPS to providers and the object store; nothing
# else, because the smaller the image the less there is to keep patched.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# An unprivileged user: neither service needs root, and S2's drivers refuse to run
# the VMM as root anyway.
RUN useradd --system --create-home --uid 10001 agent
COPY --from=build /src/target/release/agent-s1 /usr/local/bin/agent-s1
COPY --from=build /src/target/release/agent-s2 /usr/local/bin/agent-s2
COPY --from=build /src/target/release/agent-seeds /usr/local/bin/agent-seeds
COPY --from=web /web/dist /srv/web
COPY seeds /srv/seeds
# The mountpoints for the two named volumes, created here and owned by the user
# that writes them. Docker seeds a fresh named volume from the image's directory —
# ownership included — so without this the volume arrives owned by root and the
# unprivileged service cannot write a single object into it.
RUN mkdir -p /srv/state /srv/registry && chown -R agent:agent /srv/state /srv/registry
USER agent
WORKDIR /srv
