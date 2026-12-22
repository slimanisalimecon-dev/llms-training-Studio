FROM rust:1.83-slim AS builder
WORKDIR /app
COPY . .
RUN cargo build --release -p api-server

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/api-server /usr/local/bin/api-server
COPY migrations /migrations
EXPOSE 8080
CMD ["api-server"]
