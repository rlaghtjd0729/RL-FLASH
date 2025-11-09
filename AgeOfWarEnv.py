import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mss
import cv2
import pyautogui
import time
# PyTesseract는 OCR 로직에 필요하며, Tesseract 엔진 설치가 선행되어야 합니다.
import pytesseract 

pyautogui.PAUSE = 0.05

class AgeOfWarEnv(gym.Env):
    """
    '전쟁시대' 게임을 위한 사용자 정의 강화 학습 환경
    """
    def __init__(self, game_window_info):
        super(AgeOfWarEnv, self).__init__()

        # 5가지 상태: [자원량(0~100), 유닛1_준비, 유닛2_준비, 유닛3_준비, 진화_준비]
        self.observation_space = spaces.Box(
            low=0, high=100, shape=(5,), dtype=np.float32 # 5차원으로 확장
        )

        # 5가지 행동: 0: 대기, 1: 유닛 1, 2: 유닛 2, 3: 유닛 3, 4: 진화 클릭
        self.action_space = spaces.Discrete(5) # 5개 행동으로 확장

        # 게임 창 캡처 설정
        self.monitor = game_window_info
        self.sct = mss.mss()

        self.last_observation = None
        
        # 🚨 좌표값 최종 확정 (모든 값은 제공해주신 좌표를 기반으로 계산됨)
        # click_coord: 전체 화면 절대 좌표 (PyAutoGUI용)
        # roi: 게임 창 좌상단(0,0) 기준 상대 좌표 (top, left, height, width)
        self.unit_buttons = {
            1: {'click_coord': (974, 155),  'roi': (42, 795, 50, 50)}, # 유닛 1
            2: {'click_coord': (1047, 156), 'roi': (43, 868, 50, 50)}, # 유닛 2
            3: {'click_coord': (1119, 157), 'roi': (44, 940, 50, 50)}, # 유닛 3
            4: {'click_coord': (1245, 159), 'roi': (46, 1066, 50, 50)}, # 진화 (G 좌표 사용)
        }
        
        # 자원 영역 상대 좌표: (top=4, left=28, height=30, width=50)로 확정
        self.RESOURCE_AREA_RELATIVE = (4, 28, 30, 50) 
        self.MAX_RESOURCE = 1000 

# --- 보조 함수: 쿨타임 감지 ---
    def _is_button_ready(self, button_id, img_bgr):
        """특정 버튼 영역을 분석하여 클릭 가능한지 (쿨타임이 찼는지) 판단합니다."""
        
        roi_info = self.unit_buttons[button_id]['roi']
        r_top, r_left, r_h, r_w = roi_info
        
        button_roi = img_bgr[r_top : r_top + r_h, r_left : r_left + r_w]
        
        # 활성화된 하늘색 범위 (이전 논의 기반 BGR 값)
        lower_active_color = np.array([150, 100, 50])
        upper_active_color = np.array([255, 255, 200]) 
        
        mask = cv2.inRange(button_roi, lower_active_color, upper_active_color)
        active_pixels = cv2.countNonZero(mask)
        total_pixels = button_roi.shape[0] * button_roi.shape[1]
        
        ready_threshold = 0.50 # 50% 이상 활성화 색상이어야 준비됨
        
        return active_pixels / total_pixels > ready_threshold

# --- 보조 함수: OCR 기반 자원 추출 ---
    def _extract_resource(self, resource_roi):
        """자원량 영역에서 숫자를 추출합니다 (Tesseract OCR 사용)."""
        
        gray_roi = cv2.cvtColor(resource_roi, cv2.COLOR_BGR2GRAY)
        
        # 폰트 색상에 따라 임계값 조정 (밝은 글씨 분리)
        _, binary_roi = cv2.threshold(gray_roi, 180, 255, cv2.THRESH_BINARY_INV) 
        
        try:
            config = '--psm 7 -c tessedit_char_whitelist=0123456789'
            text = pytesseract.image_to_string(binary_roi, config=config)
            
            resource_str = ''.join(filter(str.isdigit, text))
            
            return int(resource_str) if resource_str else 0
                
        except Exception as e:
            # print(f"OCR Error: {e}") 
            return 0

# --- 핵심 함수: 관측 (Observation) ---
    def _get_observation(self):
        """화면을 캡처하고 학습 가능한 상태 값으로 변환"""
        sct_img = self.sct.grab(self.monitor)
        img = np.array(sct_img, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # 1. 자원량 추출
        r_top, r_left, r_h, r_w = self.RESOURCE_AREA_RELATIVE
        resource_roi = img_bgr[r_top : r_top + r_h, r_left : r_left + r_w]
        resource_value = self._extract_resource(resource_roi)
        
        # 2. 유닛 및 진화 쿨타임 상태 추출
        unit1_ready = self._is_button_ready(1, img_bgr)
        unit2_ready = self._is_button_ready(2, img_bgr)
        unit3_ready = self._is_button_ready(3, img_bgr)
        evolve_ready = self._is_button_ready(4, img_bgr)

        # 3. 상태 배열 (Observation) 생성 및 정규화
        current_state = np.array([
            min(100.0, (resource_value / self.MAX_RESOURCE) * 100.0), # 자원량
            100.0 if unit1_ready else 0.0, 
            100.0 if unit2_ready else 0.0,
            100.0 if unit3_ready else 0.0, # 유닛 3 추가
            100.0 if evolve_ready else 0.0
        ], dtype=np.float32)

        return current_state

    def _execute_action(self, action):
        """AI 판단 게임 입력으로 전환"""
        # 액션 맵핑 (0=대기, 1=유닛1, 2=유닛2, 3=유닛3, 4=진화)
        action_map = {
            0: None,
            1: self.unit_buttons[1]['click_coord'], 
            2: self.unit_buttons[2]['click_coord'],
            3: self.unit_buttons[3]['click_coord'],
            4: self.unit_buttons[4]['click_coord']
        }

        if action != 0:
            x, y = action_map[action]
            pyautogui.click(x, y)

    def step(self, action):
        """AI 입력 후 환경 변화 계산"""
        self._execute_action(action)
        time.sleep(0.1)

        new_observation = self._get_observation()

        reward = 0.1 # 초기 보상 설정
        
        # 🚨 향후 과제: 보상 및 종료 조건 로직을 여기에 추가해야 합니다.
        terminated = False
        truncated = False

        self.last_observation = new_observation

        return new_observation, reward, terminated, truncated, {}
    
    def reset(self, seed=None, options=None):
        """새로운 에피소드 들어갈 때 환경 초기화"""
        super().reset(seed=seed)

        # 🚨 향후 과제: 게임 시작 버튼 또는 다시 시작 버튼 클릭 로직 추가 필요
        time.sleep(2) 

        initial_observation = self._get_observation()
        self.last_observation = initial_observation

        return initial_observation, {}
        
    def render(self):
        pass

    def close(self):
        pass

# =========================================================================
# 실행
# =========================================================================

if __name__ == '__main__':
    
    # 🚨 최종 확정된 캡처 영역
    GAME_WINDOW = {
        'top': 88,    
        'left': 154,   
        'width': 1164, 
        'height': 807  
    }
    
    env = AgeOfWarEnv(GAME_WINDOW)

    obs, info = env.reset()
    print("초기 관측값:", obs)

    for i in range(10):
        # 5가지 행동 중 무작위 선택 (0, 1, 2, 3, 4)
        action = env.action_space.sample() 
        print(f"\n--- Step {i+1}: Action {action} 실행 ---")

        obs, reward, terminated, truncated, info = env.step(action)

        print("새 관측값:", obs)
        print("보상:", reward)

        if terminated or truncated:
            print("에피소드 종료. 리셋")
            env.reset()

    env.close()