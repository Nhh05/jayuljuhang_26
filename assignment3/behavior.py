"""차로 유지, 앞차 추종, 차선 변경을 위한 행동 계획 및 제어."""
import math

import numpy as np

from perception import Camera, VEHICLE_CLASSES
from signal_stop import SignalStop


class FollowBehavior:
    MAX_CRUISE_SPEED_KMH = 70.0
    LANE_CHANGE_PREDICTION_S = 2.0
    VEHICLE_LOOKAHEAD_M = 60.0

    def __init__(self):
        self.camera = Camera()
        self.signal = SignalStop(self.camera)
        self.lane_side = None
        self.state = 'cruise'
        self.clear_frames = 0
        self.previous_vehicles = []
        self.vehicle_frame_time = None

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
        divider = lines[1]
        if self.lane_side is None:
            # d0가 양수면 자차는 중앙선 왼쪽에 있습니다.
            self.lane_side = -1 if road['d0'] > 0.3 else 1
        lane = self.lane_center(lines, self.lane_side)
        upcoming_turn = self.upcoming_turn(divider)
        planning_lines = lines
        if upcoming_turn < math.radians(8):
            headings = np.arctan2(np.diff(divider[20:, 0]), np.diff(divider[20:, 1]))
            if np.all(np.abs(headings) < math.radians(12)):
                # 거의 직선인 구간에서는 차로 끝의 진행 방향으로 인식 범위를 연장합니다.
                direction = (lines[:, -1] - lines[:, -5]) / 4.0
                steps = np.arange(1, 81)[None, :, None]
                planning_lines = np.concatenate((lines, lines[:, -1:] + direction[:, None] * steps), axis=1)
        planning_divider = planning_lines[1]
        planning_lane = self.lane_center(planning_lines, self.lane_side)
        vehicles = self.vehicle_positions(boxes)
        tracked_vehicles = self.track_vehicles(vehicles, frame_time)
        distance = self.lead_distance(planning_lane, vehicles, divider=planning_divider, side=self.lane_side)
        approach_distance = max(9.0, speed_kmh / 3.6 * 1.5 + 4.0)
        change_distance = max(15.0, speed_kmh / 3.6 * 3.0 + 5.0)
        release_distance = approach_distance + 3.0
        signal_speed = self.signal.speed_limit(boxes, speed_kmh, frame_time)
        target_speed = min(self.MAX_CRUISE_SPEED_KMH, signal_speed)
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
            planning_other_lane = self.lane_center(planning_lines, -self.lane_side)
            clearance = min(28.0, max(17.0, change_distance + 4.0))
            other_distance = self.lead_distance(
                planning_other_lane, vehicles, lateral_margin=1.5,
                divider=planning_divider, side=-self.lane_side,
            )
            predicted_gap = self.lead_distance(
                planning_other_lane, tracked_vehicles, lateral_margin=1.5,
                divider=planning_divider, side=-self.lane_side,
                prediction_time=self.LANE_CHANGE_PREDICTION_S,
            )
            if debug_metrics is not None:
                debug_metrics.update(lead_m=round(distance, 2), adjacent_m=round(other_distance, 2),
                                     adjacent_predicted_m=round(predicted_gap, 2),
                                     change_trigger_m=round(change_distance, 2),
                                     turn_deg=round(math.degrees(upcoming_turn), 1))
            can_change = (
                distance < change_distance
                and math.isinf(signal_speed)
                and other_distance > clearance
                and predicted_gap > clearance
                and upcoming_turn < math.radians(26)
            )
            self.clear_frames = self.clear_frames + 1 if can_change else 0
            if self.clear_frames >= 4:
                self.lane_side = -self.lane_side
                self.state = 'lane_change'
                self.clear_frames = 0
                lane = other_lane

        # 곡선의 앞쪽 점을 조향 목표로 삼되 급커브에서도 앞쪽 점만 씁니다.
        lookahead = float(np.clip(4.5 + speed_kmh / 12, 5, 8))
        if self.state == 'lane_change':
            lookahead += 2.5
        else:
            # 커브에서는 가까운 차로 중심을 따라 바깥쪽으로 벌어지는 편차를 줄입니다.
            lookahead -= float(np.clip(upcoming_turn / math.radians(22), 0, 1)) * 2.0
        ahead = lane[lane[:, 1] > 1.7]
        if not len(ahead):
            return [0.0, target_speed]
        x, y = ahead[np.argmin(np.abs(ahead[:, 1] - lookahead))]
        rear_to_target = y + 1.64
        curvature = 2 * x / (x * x + rear_to_target * rear_to_target)
        steer = np.clip(math.atan(3.24 * curvature) * 30 / 0.4, -30, 30)
        return [float(steer), target_speed]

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
            if not 1.2 < y < self.VEHICLE_LOOKAHEAD_M:
                continue
            positions.append((x_min, x_max, y))
        return positions

    def track_vehicles(self, vehicles, frame_time):
        previous_time = self.vehicle_frame_time
        self.vehicle_frame_time = frame_time
        dt = frame_time - previous_time if previous_time is not None else 0.0
        tracked = [(*vehicle, None) for vehicle in vehicles]
        if 0.0 < dt <= 0.5:
            candidates = []
            for index, (left, right, y) in enumerate(vehicles):
                for previous_index, (old_left, old_right, old_y, relative_speed) in enumerate(self.previous_vehicles):
                    dx = abs((left + right - old_left - old_right) / 2)
                    expected_y = old_y + (relative_speed or 0.0) * dt
                    dy = abs(y - expected_y)
                    if dx < 0.8 and dy < 0.6 + 15.0 * dt:
                        candidates.append((math.hypot(dx, dy), index, previous_index))
            matched_previous = set()
            for _, index, previous_index in sorted(candidates):
                if tracked[index][3] is not None or previous_index in matched_previous:
                    continue
                left, right, y = vehicles[index]
                _, _, old_y, old_speed = self.previous_vehicles[previous_index]
                measured_speed = (y - old_y) / dt
                if old_speed is not None:
                    weight = dt / (0.25 + dt)
                    measured_speed = old_speed + weight * (measured_speed - old_speed)
                tracked[index] = (left, right, y, measured_speed)
                matched_previous.add(previous_index)
        self.previous_vehicles = tracked
        return tracked

    @staticmethod
    def lead_distance(lane, vehicles, lateral_margin=1.25, *, divider, side, prediction_time=0.0):
        distance = math.inf
        for vehicle in vehicles:
            x_min, x_max, y = vehicle[:3]
            divider_x = divider[np.argmin(np.abs(divider[:, 1] - y)), 0]
            vehicle_center_x = (x_min + x_max) / 2
            center_offset = (vehicle_center_x - divider_x) * side
            if center_offset < 0.0:
                # 중심선 근처에서는 박스가 현재 차로 안쪽까지 들어올 때만 양쪽에 반영합니다.
                inside_edge = x_max if side > 0 else x_min
                intrusion = (inside_edge - divider_x) * side
                if center_offset < -0.25 or intrusion < 0.9:
                    continue
            lane_x, lane_y = lane[np.argmin(np.abs(lane[:, 1] - y))]
            if abs(lane_y - y) < 1.5 and x_min <= lane_x + lateral_margin and x_max >= lane_x - lateral_margin:
                gap = float(y)
                if prediction_time and vehicle[3] is not None:
                    gap = max(0.0, gap + min(0.0, vehicle[3]) * prediction_time)
                distance = min(distance, gap)
        return distance