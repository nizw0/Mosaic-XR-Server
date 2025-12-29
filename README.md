# Mosaic-XR-Server

## Instructions

### Build Image (Optional)

```bash
# Make sure you're under work directory
docker build .
```

### Docker Run

```bash
# Default expose port with the image we use before
docker run -d -p 8080:8080 nizw0/mosaic-xr-server:v0.0.10
# Or fill by yourself
docker run -d -p <port>:8080 <image>
```

### Server Execution

```bash
docker exec -it <container id> bash
# Install dependencies
uv sync
# Execute
uv run server.py
```
