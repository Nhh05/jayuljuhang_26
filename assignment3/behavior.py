"""차로 유지, 앞차 추종, 차선 변경을 위한 행동 계획 및 제어."""
import math

import numpy as np

from perception import Camera, VEHICLE_CLASSES
from signal_stop import SignalStop


class FollowBehavior:
    MAX_CRUISE_SPEED_KMH = 80.0
    MAX_LANE_CHANGE_SPEED_KMH = 40.0
    CHANGE_PREVIEW_S = 2.0
    CHANGE_HALF_WIDTH_M = 1.25
    CHANGE_FRONT_GAP_M = 3.0
    CHANGE_VEHICLE_LENGTH_M = 5.0

    def __init__(self):
        self.camera = Camera()
        self.signal = SignalStop(self.camera)
        self.lane_side = None
        self.state = 'cruise'
        self.clear_frames = 0

    @staticmethod
    def lane_center(lines, side):
        edge = lines[0 if side < 0 else 2]
        return (lines[1] + edge) / 2

    @staticmethod
    def upcoming_turn(center):
        # road_lines의 20, 32, 48번 점은 호 길이 0, 6, 14m에 해당합니다.
        # 개별 곡률 값보다 이 구간의 진행 방향 변화로 급커브를 판단합니다.
        near = center[32] - center[20]
        far = center[48] - center[32]
        cross = near[0] * far[1] - near[1] * far[0]
        return abs(math.atan2(cross, np.dot(near, far)))

    def command(self, road, boxes, speed_kmh, debug_metrics=None, *, frame_time=0.0):
        lines = road['lines']
        if self.lane_side is None:
            # d0가 양수면 자차는 중앙선 왼쪽에 있습니다.
            self.lane_side = -1 if road['d0'] > 0.3 else 1
        lane = self.lane_center(lines, self.lane_side)
        upcoming_turn = self.upcoming_turn(lines[1])
        vehicles = self.vehicle_positions(boxes)
        distance = self.lead_distance(lane, vehicles)
        approach_distance = max(9.0, speed_kmh / 3.6 * 1.5 + 4.0)
        change_preview_m = self.MAX_LANE_CHANGE_SPEED_KMH / 3.6 * self.CHANGE_PREVIEW_S
        change_distance = max(change_preview_m + self.CHANGE_FRONT_GAP_M, speed_kmh / 3.6 * 2.5 + 5.0)
        release_distance = approach_distance + 3.0
        signal_speed = self.signal.speed_limit(boxes, speed_kmh, frame_time)
        if debug_metrics is not None:
            debug_metrics.update(signal_m=self.signal.distance, signal_wait=self.signal.waiting)

        if self.state == 'lane_change':
            # 목표 차로의 중심에 합류할 때까지 반대쪽으로 전환하지 않습니다.
            if np.min(np.linalg.norm(lane, axis=1)) < 0.45 and abs(road['theta0']) < 0.15:
                self.state = 'follow' if distance < approach_distance else 'cruise'
        else:
            if self.state == 'cruise' and distance < approach_distance:
                self.state = 'follow'
            elif self.state == 'follow' and distance > release_distance:
                self.state = 'cruise'

            other_lane = self.lane_center(lines, -self.lane_side)
            clearance = min(28.0, max(17.0, change_distance + 4.0))
            other_distance = self.lead_distance(other_lane, vehicles, lateral_margin=1.5)
            if debug_metrics is not None:
                debug_metrics.update(lead_m=round(distance, 2), adjacent_m=round(other_distance, 2),
                                     change_trigger_m=round(change_distance, 2),
                                     turn_deg=round(math.degrees(upcoming_turn), 1))
            can_change = (
                distance < change_distance
                and math.isinf(signal_speed)
                and other_distance > clearance
                and upcoming_turn < math.radians(26)
            )
            if debug_metrics is not None:
                debug_metrics['change_path_clear'] = None
            if can_change:
                can_change = self.change_path_clear(lines, lane, other_lane, vehicles, change_preview_m)
                if debug_metrics is not None:
                    debug_metrics['change_path_clear'] = can_change
            self.clear_frames = self.clear_frames + 1 if can_change else 0
            if self.clear_frames >= 4:
                self.lane_side = -self.lane_side
                self.state = 'lane_change'
                self.clear_frames = 0
                lane, distance = other_lane, other_distance

        # 곡선의 앞쪽 점을 조향 목표로 삼되 급커브에서도 앞쪽 점만 씁니다.
        lookahead = float(np.clip(4.5 + speed_kmh / 12, 5, 8))
        if self.state == 'lane_change':
            lookahead += 2.5
        else:
            # 커브에서는 가까운 차로 중심을 따라 바깥쪽으로 벌어지는 편차를 줄입니다.
            lookahead -= float(np.clip(upcoming_turn / math.radians(22), 0, 1)) * 2.0
        ahead = lane[lane[:, 1] > 1.7]
        if not len(ahead):
            return [0.0, min(5.0, signal_speed)]
        # 감속으로 목표 거리가 바뀔 때 조향 목표가 샘플 사이에서 갑자기 이동하지 않게 합니다.
        closest = int(np.argmin(np.abs(ahead[:, 1] - lookahead)))
        x, y = ahead[closest]
        for neighbor in ahead[max(0, closest - 1):closest + 2]:
            next_x, next_y = neighbor
            if (y < lookahead < next_y) or (next_y < lookahead < y):
                fraction = (lookahead - y) / (next_y - y)
                x += fraction * (next_x - x)
                y = lookahead
                break
        rear_to_target = y + 1.64
        curvature = 2 * x / (x * x + rear_to_target * rear_to_target)
        steer = np.clip(math.atan(3.24 * curvature) * 30 / 0.4, -30, 30)
        # 앞쪽 커브도 속도 계획에 반영해 진입 전에 감속합니다.
        road_curvature = upcoming_turn / 7.0
        lateral_acceleration = 1.8
        min_speed_curvature = lateral_acceleration / (self.MAX_CRUISE_SPEED_KMH / 3.6) ** 2
        speed_curvature = max(abs(curvature), road_curvature, min_speed_curvature)
        cruise_speed = float(np.clip(
            3.6 * math.sqrt(lateral_acceleration / speed_curvature), 9, self.MAX_CRUISE_SPEED_KMH
        ))

        target_speed = cruise_speed
        if self.state == 'follow':
            target_speed = min(cruise_speed, max(0.0, (distance - 4.5) * 2.0))
        elif self.state == 'lane_change':
            # 옆으로 충분히 이동하기 전에는 기존 차로의 앞차도 고려합니다.
            previous_lane = self.lane_center(lines, -self.lane_side)
            if road['d0'] * self.lane_side > -0.8:
                distance = min(distance, self.lead_distance(previous_lane, vehicles))
            target_speed = min(cruise_speed, self.MAX_LANE_CHANGE_SPEED_KMH, max(0.0, (distance - 3.7) * 2.5))
        target_speed = min(target_speed, signal_speed)
        if debug_metrics is not None:
            debug_metrics.update(cruise_kmh=round(cruise_speed, 2), target_kmh=round(target_speed, 2),
                                 steer_deg=round(float(steer), 2), lookahead_m=round(float(y), 2))
        return [float(steer), target_speed]

    @classmethod
    def change_path_clear(cls, lines, lane, other_lane, vehicles, length):
        forward = np.linspace(0.0, length, math.ceil(length / 0.25) + 1)
        left, _, right = lines
        for line in (left, right, lane, other_lane):
            if (not np.isfinite(line).all() or line[0, 1] > 0.0 or line[-1, 1] < length
                    or np.any(np.diff(line[:, 1]) <= 0.0)):
                return False

        current_x = np.interp(forward, lane[:, 1], lane[:, 0])
        target_x = np.interp(forward, other_lane[:, 1], other_lane[:, 0])
        progress = forward / length
        blend = progress**2 * (3.0 - 2.0 * progress)
        path_x = (current_x - current_x[0]) * (1.0 - blend) + target_x * blend
        path_left = path_x - cls.CHANGE_HALF_WIDTH_M
        path_right = path_x + cls.CHANGE_HALF_WIDTH_M
        if np.any(path_left < np.interp(forward, left[:, 1], left[:, 0])) or np.any(
            path_right > np.interp(forward, right[:, 1], right[:, 0])
        ):
            return False

        for x_min, x_max, y in vehicles:
            # 검출한 차량 후면부터 차체 길이만큼의 구간을 장애물로 봅니다.
            longitudinal_overlap = (forward <= y + cls.CHANGE_VEHICLE_LENGTH_M) & (
                y <= forward + cls.CHANGE_FRONT_GAP_M
            )
            overlaps = (x_min <= path_right) & (x_max >= path_left)
            if np.any(longitudinal_overlap & overlaps):
                return False
        return True

    def vehicle_positions(self, boxes):
        positions = []
        for box in boxes:
            if box['name'] not in VEHICLE_CLASSES:
                continue
            left, _, right, bottom = box['xyxy']
            points, valid = self.camera.pixel_to_ground([[left, bottom], [right, bottom]])
            if not valid.all():
                continue
            # 픽셀 박스 하단을 지면에 투영해 앞차 후면 위치를 근사합니다.
            x_min, y = points[0]
            x_max = points[1, 0]
            if not 1.2 < y < 30:
                continue
            positions.append((x_min, x_max, y))
        return positions

    @staticmethod
    def lead_distance(lane, vehicles, lateral_margin=1.25):
        distance = math.inf
        for x_min, x_max, y in vehicles:
            lane_x, lane_y = lane[np.argmin(np.abs(lane[:, 1] - y))]
            if abs(lane_y - y) < 1.5 and x_min <= lane_x + lateral_margin and x_max >= lane_x - lateral_margin:
                distance = min(distance, float(y))
        return distance
