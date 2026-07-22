# api-gateway — multi-stage build, stdlib only (CONTRACTS.md §4).
# Pin the build stage to the NATIVE builder arch ($BUILDPLATFORM) and cross-compile to the
# target arch. On an arm64 host with DOCKER_DEFAULT_PLATFORM=linux/amd64 this avoids running
# the Go toolchain under emulation, which crashes (fatal error: lfstack.push).
FROM --platform=$BUILDPLATFORM golang:1.24 AS build
ARG TARGETOS
ARG TARGETARCH
WORKDIR /src
COPY go.mod ./
# No go.sum: stdlib-only module has no external deps (CONTRACTS.md §4).
COPY . ./
RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build -o /out/api-gateway .

# :nonroot runs the process as uid 65532, not root, limiting blast radius on compromise.
FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/api-gateway /api-gateway
EXPOSE 8080
USER nonroot
ENTRYPOINT ["/api-gateway"]
