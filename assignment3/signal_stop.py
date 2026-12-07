"""검출된 신호등의 높이와 정지선 오프셋으로 정지 목표를 추정한다."""
import math


class SignalStop:
    # 발광 패널 중심 높이: 3.6 - 1.13 + 0.5 m.
    LAMP_HEIGHT = 2.97
    # 최대 정지선 오프셋 + 차량 중심에서 앞 범퍼까지 + 정지 여유.
    STOP_OFFSET = 18.0 + 2.6 + 2.5

    def __init__(self, camera):
        self.camera = camera
        self.distance = None
        self.last_time = None
        self.waiting = False

    def speed_limit(self, boxes, speed_kmh, frame_time):
        if self.distance is not None and self.last_time is not None:
            dt = max(0.0, frame_time - self.last_time)
            self.distance -= speed_kmh / 3.6 * dt
        self.last_time = frame_time

        lights = []
        for box in boxes:
            if box['name'] not in ('traffic_light_red', 'traffic_light_green'):
                continue
            x1, y1, x2, y2 = box['xyxy']
            u, v = (x1 + x2) / 2, (y1 + y2) / 2
            down = (v - self.camera.cy) / self.camera.fx
            pitch = math.radians(self.camera.pitch_deg)
            ray_up = -down * math.cos(pitch) - math.sin(pitch)
            if ray_up <= 0:
                continue
            depth = (self.LAMP_HEIGHT - self.camera.mount_height_m) / ray_up
            x = (u - self.camera.cx) / self.camera.fx * depth
            y = self.camera.mount_forward_m + depth * (math.cos(pitch) - down * math.sin(pitch))
            if x > 0.3 and 9 < y < 55:
                lights.append((y, box['name']))

        if self.distance is None:
            self.distance = min((y for y, name in lights if name == 'traffic_light_red'), default=None)
        else:
            nearby = [(y, name) for y, name in lights if abs(y - self.distance) < 8.0]
            if nearby:
                y, name = min(nearby, key=lambda light: abs(light[0] - self.distance))
                if name == 'traffic_light_green':
                    self.distance = None
                    self.waiting = False
                elif not self.waiting:
                    self.distance = 0.75 * self.distance + 0.25 * y

        if self.distance is None:
            return math.inf
        remaining = self.distance - self.STOP_OFFSET
        if remaining <= 0.7:
            self.waiting = True
        if self.waiting:
            return 0.0
        return min(3.6 * math.sqrt(2.0 * remaining), max(3.0, 2.8 * remaining))
