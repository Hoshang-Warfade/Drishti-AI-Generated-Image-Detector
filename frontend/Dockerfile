# Stage 1: Build React
FROM node:22-bookworm-slim AS build

WORKDIR /app

COPY frontend/package.json frontend/package-lock.json ./

RUN npm ci

COPY frontend/index.html frontend/vite.config.js ./
COPY frontend/src/ ./src/
COPY frontend/public/ ./public/

RUN npm run build

# Stage 2: Production runtime
FROM nginx:stable-alpine

RUN apk upgrade --no-cache

RUN rm -rf /usr/share/nginx/html/*

COPY --from=build /app/dist/ /usr/share/nginx/html/

COPY deploy/nginx/drishti.conf /etc/nginx/conf.d/default.conf

EXPOSE 8080

CMD ["nginx", "-g", "daemon off;"]