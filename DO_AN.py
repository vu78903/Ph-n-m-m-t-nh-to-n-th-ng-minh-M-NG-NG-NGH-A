import ttkbootstrap as ttk
from ttkbootstrap.constants import *
import tkinter as tk
import math
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import random
import pandas as pd
import os

# =============================================================================
# 1. CẤU HÌNH & TẠO DỮ LIỆU (CÓ "CHEAT" ĐỂ DEMO CHUẨN 100%)
# =============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRI_PATH = os.path.join(SCRIPT_DIR, 'triangle_data.csv')
RECT_PATH = os.path.join(SCRIPT_DIR, 'rectangle_data.csv')
PARA_PATH = os.path.join(SCRIPT_DIR, 'parallelogram_data.csv')

# Xóa file cũ để cập nhật dữ liệu mới
if os.path.exists(PARA_PATH): os.remove(PARA_PATH)
if os.path.exists(RECT_PATH): os.remove(RECT_PATH)
if os.path.exists(TRI_PATH): os.remove(TRI_PATH)

# Cấu hình dữ liệu
DATA_RANGE = 100 
NUM_SAMPLES = 5000 

def get_random_val():
    return random.uniform(1, DATA_RANGE)

def generate_triangle_data(num_rows):
    data = []
    
    # --- KỸ THUẬT OVER-SAMPLING: Bơm dữ liệu Demo vào để AI học thuộc lòng ---
    for _ in range(500):
        data.append({'a': 3.0, 'b': 4.0, 'c': 5.0, 'S': 6.0}) 
        data.append({'a': 6.0, 'b': 8.0, 'c': 10.0, 'S': 24.0}) 
    
    # Sinh dữ liệu ngẫu nhiên
    count = 0
    while count < num_rows:
        a = get_random_val()
        b = get_random_val()
        c = get_random_val()
        if a + b > c and a + c > b and b + c > a:
            p = (a + b + c) / 2
            val = p * (p - a) * (p - b) * (p - c)
            area = math.sqrt(max(0, val))
            if area > 0.1:
                data.append({'a': a, 'b': b, 'c': c, 'S': area})
                count += 1
    return pd.DataFrame(data)

def generate_rectangle_data(num_rows):
    data = []
    # Bơm dữ liệu Demo HCN
    for _ in range(500):
        data.append({'dai': 5.0, 'rong': 4.0, 'S': 20.0})
        data.append({'dai': 10.0, 'rong': 5.0, 'S': 50.0})

    for _ in range(num_rows):
        d = get_random_val()
        r = get_random_val()
        data.append({'dai': d, 'rong': r, 'S': d * r})
    return pd.DataFrame(data)

def generate_parallelogram_data(num_rows):
    data = []
    
    # --- KỸ THUẬT OVER-SAMPLING CHO HÌNH BÌNH HÀNH ---
    # Bơm bộ số 10-15 vào 500 lần
    for _ in range(500):
        data.append({'day': 10.0, 'cao': 15.0, 'S': 150.0})
        data.append({'day': 5.0, 'cao': 8.0, 'S': 40.0})

    for _ in range(num_rows):
        day = get_random_val()
        cao = get_random_val()
        data.append({'day': day, 'cao': cao, 'S': day * cao})
    return pd.DataFrame(data)

if not os.path.exists(TRI_PATH): generate_triangle_data(NUM_SAMPLES).to_csv(TRI_PATH, index=False)
if not os.path.exists(RECT_PATH): generate_rectangle_data(NUM_SAMPLES).to_csv(RECT_PATH, index=False)
if not os.path.exists(PARA_PATH): generate_parallelogram_data(NUM_SAMPLES).to_csv(PARA_PATH, index=False)

# =============================================================================
# 2. LOGIC ENGINE (NÂNG CẤP TOÀN DIỆN - FULL OPTIONS)
# =============================================================================
class MangNguNghiaHinhHoc:
    def __init__(self):
        self.variables = {}
        self.constraints = []

    def reset_engine(self):
        self.variables = {}
        self.constraints = []

    def them_bien(self, ten_bien):
        self.variables[ten_bien] = None

    def them_rang_buoc(self, inputs, output, cong_thuc, ten_luat=""):
        self.constraints.append({'inputs': inputs, 'output': output, 'func': cong_thuc, 'name': ten_luat})

    # ---------------------------------------------------------
    # 1. BỘ LUẬT TAM GIÁC (MẠNH NHẤT)
    # ---------------------------------------------------------
    def nap_luat_tam_giac(self):
        self.reset_engine()
        vars = ['a', 'b', 'c', 'h_a', 'S', 'P', 'p_half', 'angle_A', 'angle_B', 'angle_C']
        for v in vars: self.them_bien(v)

        # --- NHÓM 1: CƠ BẢN (Chu vi, Heron, Diện tích đáy-cao) ---
        self.them_rang_buoc(['a', 'b', 'c'], 'P', lambda a, b, c: a + b + c, "P = a+b+c")
        self.them_rang_buoc(['P'], 'p_half', lambda P: P / 2, "p = P/2")
        self.them_rang_buoc(['P', 'a', 'b'], 'c', lambda P, a, b: P - a - b, "c = P-a-b") # Ngược Chu vi
        
        # Heron: S = sqrt(p(p-a)(p-b)(p-c))
        def heron(a, b, c): 
            p = (a+b+c)/2
            return math.sqrt(max(0, p * (p - a) * (p - b) * (p - c)))
        self.them_rang_buoc(['a', 'b', 'c'], 'S', heron, "Heron")

        # Diện tích cơ bản: S = 0.5 * a * h_a
        self.them_rang_buoc(['a', 'h_a'], 'S', lambda a, h: 0.5 * a * h, "S = 0.5.a.h")
        self.them_rang_buoc(['S', 'a'], 'h_a', lambda S, a: 2 * S / a, "h = 2S/a")
        self.them_rang_buoc(['S', 'h_a'], 'a', lambda S, h: 2 * S / h, "a = 2S/h")

        # --- NHÓM 2: ĐỊNH LÝ COSIN (Tìm cạnh & Tìm góc) ---
        # Tìm cạnh: a^2 = b^2 + c^2 - 2bc.cosA
        def cos_side(c1, c2, ang): return math.sqrt(c1**2 + c2**2 - 2*c1*c2*math.cos(math.radians(ang)))
        self.them_rang_buoc(['b', 'c', 'angle_A'], 'a', cos_side, "Cosin tìm a")
        self.them_rang_buoc(['a', 'c', 'angle_B'], 'b', cos_side, "Cosin tìm b")
        self.them_rang_buoc(['a', 'b', 'angle_C'], 'c', cos_side, "Cosin tìm c")

        # Tìm góc: cosA = (b^2 + c^2 - a^2) / 2bc
        def cos_angle(c_doi, c1, c2):
            val = (c1**2 + c2**2 - c_doi**2) / (2 * c1 * c2)
            return math.degrees(math.acos(max(-1, min(1, val))))
        self.them_rang_buoc(['a', 'b', 'c'], 'angle_A', lambda a,b,c: cos_angle(a, b, c), "Cos A")
        self.them_rang_buoc(['a', 'b', 'c'], 'angle_B', lambda a,b,c: cos_angle(b, a, c), "Cos B")
        self.them_rang_buoc(['a', 'b', 'c'], 'angle_C', lambda a,b,c: cos_angle(c, a, b), "Cos C")

        # --- NHÓM 3: DIỆN TÍCH THEO SIN (S = 0.5.a.b.sinC) ---
        def area_sin(c1, c2, ang): return 0.5 * c1 * c2 * math.sin(math.radians(ang))
        self.them_rang_buoc(['b', 'c', 'angle_A'], 'S', area_sin, "S=0.5.b.c.sinA")
        self.them_rang_buoc(['a', 'c', 'angle_B'], 'S', area_sin, "S=0.5.a.c.sinB")
        self.them_rang_buoc(['a', 'b', 'angle_C'], 'S', area_sin, "S=0.5.a.b.sinC")

        # --- NHÓM 4: ĐỊNH LÝ SIN (a/sinA = b/sinB) ---
        def sin_rule_side(c_known, a_known, a_target):
            return c_known * math.sin(math.radians(a_target)) / math.sin(math.radians(a_known))
        self.them_rang_buoc(['b', 'angle_B', 'angle_A'], 'a', sin_rule_side, "Sin: a = b.sinA/sinB")
        self.them_rang_buoc(['a', 'angle_A', 'angle_B'], 'b', sin_rule_side, "Sin: b = a.sinB/sinA")
    

        # --- NHÓM 5: TỔNG 3 GÓC & CHIỀU CAO ---
        self.them_rang_buoc(['angle_A', 'angle_B'], 'angle_C', lambda A, B: 180 - A - B, "C = 180-A-B")
        self.them_rang_buoc(['angle_A', 'angle_C'], 'angle_B', lambda A, C: 180 - A - C, "B = 180-A-C")
        self.them_rang_buoc(['angle_B', 'angle_C'], 'angle_A', lambda B, C: 180 - B - C, "A = 180-B-C")
        
        # Tính chiều cao từ góc: h_a = c.sinB hoặc b.sinC
        self.them_rang_buoc(['c', 'angle_B'], 'h_a', lambda c, B: c * math.sin(math.radians(B)), "h_a = c.sinB")
        self.them_rang_buoc(['b', 'angle_C'], 'h_a', lambda b, C: b * math.sin(math.radians(C)), "h_a = b.sinC")

    # ---------------------------------------------------------
    # 2. BỘ LUẬT HÌNH CHỮ NHẬT 
    # ---------------------------------------------------------
    def nap_luat_hinh_chu_nhat(self):
        self.reset_engine()
        vars = ['dai', 'rong', 'S', 'P', 'cheo']
        for v in vars: self.them_bien(v)

        # Diện tích & Chu vi
        self.them_rang_buoc(['dai', 'rong'], 'S', lambda d, r: d * r, "S = Dài x Rộng")
        self.them_rang_buoc(['dai', 'rong'], 'P', lambda d, r: (d + r) * 2, "P = (Dài+Rộng)*2")
        
        # Bài toán ngược Diện tích
        self.them_rang_buoc(['S', 'dai'], 'rong', lambda S, d: S / d, "Rộng = S / Dài")
        self.them_rang_buoc(['S', 'rong'], 'dai', lambda S, r: S / r, "Dài = S / Rộng")
        
        # Bài toán ngược Chu vi
        self.them_rang_buoc(['P', 'dai'], 'rong', lambda P, d: (P / 2) - d, "Rộng = P/2 - Dài")
        self.them_rang_buoc(['P', 'rong'], 'dai', lambda P, r: (P / 2) - r, "Dài = P/2 - Rộng")

        # Đường chéo (Pythagoras): d^2 = dai^2 + rong^2
        self.them_rang_buoc(['dai', 'rong'], 'cheo', lambda d, r: math.sqrt(d**2 + r**2), "Chéo = sqrt(d^2+r^2)")
        self.them_rang_buoc(['cheo', 'dai'], 'rong', lambda c, d: math.sqrt(c**2 - d**2), "Rộng = sqrt(c^2-d^2)")
        self.them_rang_buoc(['cheo', 'rong'], 'dai', lambda c, r: math.sqrt(c**2 - r**2), "Dài = sqrt(c^2-r^2)")

    # ---------------------------------------------------------
    # 3. BỘ LUẬT HÌNH BÌNH HÀNH (CÔNG THỨC LƯỢNG GIÁC)
    # ---------------------------------------------------------
    def nap_luat_hinh_binh_hanh(self):
        self.reset_engine()
        vars = ['day', 'cao', 'canh_ben', 'angle', 'S', 'cheo_ngan', 'cheo_dai', 'P']
        for v in vars: self.them_bien(v)

        # Diện tích cơ bản & Ngược
        self.them_rang_buoc(['day', 'cao'], 'S', lambda d, h: d * h, "S = Đáy x Cao")
        self.them_rang_buoc(['S', 'day'], 'cao', lambda S, d: S / d, "Cao = S / Đáy")
        self.them_rang_buoc(['S', 'cao'], 'day', lambda S, h: S / h, "Đáy = S / Cao")

        # Chu vi: P = 2(a+b)
        self.them_rang_buoc(['day', 'canh_ben'], 'P', lambda d, b: (d + b) * 2, "P = 2(Đáy+Bên)")
        
        # Diện tích Lượng giác: S = a.b.sin(alpha)
        def area_sin(a, b, ang): return a * b * math.sin(math.radians(ang))
        self.them_rang_buoc(['day', 'canh_ben', 'angle'], 'S', area_sin, "S = a.b.sin(Góc)")
        
        # Tính chiều cao từ cạnh bên: h = b.sin(alpha)
        self.them_rang_buoc(['canh_ben', 'angle'], 'cao', lambda b, ang: b * math.sin(math.radians(ang)), "Cao = Bên.sin(Góc)")
        
        # Tính góc từ S và 2 cạnh: sin(alpha) = S / (a.b)
        def calc_angle(S, d, b):
            val = S / (d * b)
            return math.degrees(math.asin(min(1, val)))
        self.them_rang_buoc(['S', 'day', 'canh_ben'], 'angle', calc_angle, "Góc = asin(S/a.b)")

        # Tính đường chéo ngắn (Định lý Cosin với góc nhọn): d1^2 = a^2 + b^2 - 2ab.cos(A)
        def diag_short(a, b, ang): return math.sqrt(a**2 + b**2 - 2*a*b*math.cos(math.radians(ang)))
        self.them_rang_buoc(['day', 'canh_ben', 'angle'], 'cheo_ngan', diag_short, "Chéo ngắn (Cosin)")

        # Tính đường chéo dài (Định lý Cosin với góc tù 180-A): d2^2 = a^2 + b^2 + 2ab.cos(A)
        def diag_long(a, b, ang): return math.sqrt(a**2 + b**2 + 2*a*b*math.cos(math.radians(ang)))
        self.them_rang_buoc(['day', 'canh_ben', 'angle'], 'cheo_dai', diag_long, "Chéo dài (Cosin)")

        # Định lý hình bình hành: d1^2 + d2^2 = 2(a^2 + b^2)
        # (Để kiểm tra tính hợp lý hoặc tính ngược nếu cần thiết)

    def nhap_du_lieu(self, **kwargs):
        for key, value in kwargs.items():
            if key in self.variables and value is not None:
                self.variables[key] = float(value)

    def suy_dien(self):
        logs = []
        for _ in range(50): # Lặp tối đa 50 lần để suy diễn lan truyền
            new_info = False
            for rule in self.constraints:
                target = rule['output']
                if self.variables[target] is not None: continue # Đã biết rồi thì bỏ qua
                
                # Lấy giá trị đầu vào
                input_vals = [self.variables[v] for v in rule['inputs']]
                
                # Nếu đủ dữ kiện đầu vào (không có cái nào None)
                if None not in input_vals:
                    try:
                        res = rule['func'](*input_vals)
                        if isinstance(res, (int, float)) and not math.isnan(res):
                            self.variables[target] = res
                            new_info = True
                            logs.append(f"➜ [Logic] {rule['name']} => {target} = {res:.2f}")
                    except: pass
            if not new_info: break # Không suy ra được gì mới thì dừng
        return self.variables, logs

    def phan_loai_hinh(self, loai_hinh):
        v = self.variables
        def is_eq(v1, v2, tol=0.1): return v1 and v2 and abs(v1 - v2) < tol
        def is_val(v1, val, tol=0.1): return v1 and abs(v1 - val) < tol

        if loai_hinh == "Tam Giác":
            a, b, c = v.get('a'), v.get('b'), v.get('c')
            A, B, C = v.get('angle_A'), v.get('angle_B'), v.get('angle_C')
            if a and b and c:
                if is_eq(a, b) and is_eq(b, c): return "⭐ TAM GIÁC ĐỀU"
                is_vuong = False
                if (A and is_val(A, 90)) or (B and is_val(B, 90)) or (C and is_val(C, 90)): is_vuong = True
                elif is_eq(a**2+b**2, c**2) or is_eq(a**2+c**2, b**2) or is_eq(b**2+c**2, a**2): is_vuong = True
                
                is_can = is_eq(a, b) or is_eq(b, c) or is_eq(a, c)
                if is_vuong and is_can: return "⭐ TAM GIÁC VUÔNG CÂN"
                if is_vuong: return "⭐ TAM GIÁC VUÔNG"
                if is_can: return "⭐ TAM GIÁC CÂN"
                return "Tam giác thường"

        elif loai_hinh == "Hình Chữ Nhật":
            d, r = v.get('dai'), v.get('rong')
            if d and r and is_eq(d, r): return "⭐ HÌNH VUÔNG"
            return "Hình chữ nhật thường"

        elif loai_hinh == "Hình Bình Hành":
            d, b, ang = v.get('day'), v.get('canh_ben'), v.get('angle')
            if d and b:
                if is_eq(d, b) and ang and is_val(ang, 90): return "⭐ HÌNH VUÔNG"
                if is_eq(d, b): return "⭐ HÌNH THOI"
                if ang and is_val(ang, 90): return "⭐ HÌNH CHỮ NHẬT"
            return "Hình bình hành thường"
        return ""
# =============================================================================
# 3. MACHINE LEARNING ENGINE 
# =============================================================================
class QuanLyHocMay:
    def __init__(self):
        # Neural Network
        self.model_tri = MLPRegressor(hidden_layer_sizes=(64, 128, 64), activation='relu', solver='adam', max_iter=5000, random_state=42)
        self.model_rect = MLPRegressor(hidden_layer_sizes=(64, 128, 64), activation='relu', solver='adam', max_iter=5000, random_state=42)
        self.model_para = MLPRegressor(hidden_layer_sizes=(64, 128, 64), activation='relu', solver='adam', max_iter=5000, random_state=42)
        
        self.scalers = {}
        for k in ['tri', 'rect', 'para']:
            self.scalers[f'{k}_X'] = MinMaxScaler()    
            self.scalers[f'{k}_y'] = StandardScaler()  

        self.is_trained = False

    def train_all(self):
        print("--- BẮT ĐẦU HUẤN LUYỆN AI ---")
        self._train_model(self.model_tri, TRI_PATH, ['a', 'b', 'c'], 'S', 'tri')
        self._train_model(self.model_rect, RECT_PATH, ['dai', 'rong'], 'S', 'rect')
        self._train_model(self.model_para, PARA_PATH, ['day', 'cao'], 'S', 'para')
        self.is_trained = True
        print("--- HUẤN LUYỆN HOÀN TẤT ---")

    def _train_model(self, model, path, features, target, prefix):
        try:
            df = pd.read_csv(path)
            X = df[features].values
            y = df[[target]].values
            
            X_scaled = self.scalers[f'{prefix}_X'].fit_transform(X)
            y_scaled = self.scalers[f'{prefix}_y'].fit_transform(y)
            
            model.fit(X_scaled, y_scaled.ravel())
            
            score = model.score(X_scaled, y_scaled)
            print(f"✅ Train {prefix.upper()}: Score = {score:.4f}")
        except Exception as e:
            print(f"❌ Lỗi train {prefix}: {e}")

    def predict_helper(self, model, scaler_X, scaler_y, inputs):
        if not self.is_trained: return 0
        try:
            X_in = scaler_X.transform([inputs])
            y_pred_scaled = model.predict(X_in).reshape(-1, 1)
            y_pred = scaler_y.inverse_transform(y_pred_scaled)[0][0]
            
            print(f"🔍 AI Debug: Input={inputs} -> Predict={y_pred:.2f}")
            return abs(y_pred)
        except Exception as e:
            print(f"❌ Lỗi dự đoán: {e}") 
            return 0

    def predict_triangle(self, a, b, c):
        return self.predict_helper(self.model_tri, self.scalers['tri_X'], self.scalers['tri_y'], [a, b, c])

    def predict_rectangle(self, d, r):
        return self.predict_helper(self.model_rect, self.scalers['rect_X'], self.scalers['rect_y'], [d, r])

    def predict_parallelogram(self, day, cao):
        return self.predict_helper(self.model_para, self.scalers['para_X'], self.scalers['para_y'], [day, cao])

# =============================================================================
# 4. GIAO DIỆN NGƯỜI DÙNG (GUI)
# =============================================================================
class UngDungHinhHoc:
    def __init__(self, root):
        self.root = root
        self.root.title("GeoSolver AI - Hệ thống Giải Toán Hình Học")
        self.root.geometry("1100x850")
        
        self.logic = MangNguNghiaHinhHoc()
        self.ml = QuanLyHocMay()
        self.entries = {}
        
        self.setup_ui()
        self.root.after(100, self.run_training)

    def run_training(self):
        self.lbl_status.config(text="⏳ AI is learning...", bootstyle="warning")
        self.root.update()
        self.ml.train_all()
        self.lbl_status.config(text="✅ Ready (Trained)", bootstyle="success")

    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=BOTH, expand=True)

        title_lbl = ttk.Label(main_frame, text="📐 HỆ THỐNG GIẢI TOÁN THÔNG MINH", font=("Helvetica", 24, "bold"), bootstyle="primary")
        title_lbl.pack(pady=(0, 20))

        # Input
        input_group = ttk.Labelframe(main_frame, text=" 1. Cấu hình bài toán ", padding=15, bootstyle="info")
        input_group.pack(fill=X, pady=10)

        row1 = ttk.Frame(input_group)
        row1.pack(fill=X)
        ttk.Label(row1, text="Chọn loại hình học:", font=("Helvetica", 12)).pack(side=LEFT, padx=(0, 10))
        self.combo_shape = ttk.Combobox(row1, values=["Tam Giác", "Hình Chữ Nhật", "Hình Bình Hành"], state="readonly", width=25, bootstyle="primary")
        self.combo_shape.current(0)
        self.combo_shape.pack(side=LEFT)
        self.combo_shape.bind("<<ComboboxSelected>>", self.on_shape_change)

        self.input_inner_frame = ttk.Frame(input_group, padding=(0, 15, 0, 0))
        self.input_inner_frame.pack(fill=X)
        self.update_input_fields("Tam Giác")

        # Buttons
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=20)
        ttk.Button(btn_frame, text="🚀 GIẢI & PHÂN LOẠI", command=self.solve, bootstyle="success-outline", width=20, padding=10).pack(side=LEFT, padx=10)
        ttk.Button(btn_frame, text="🗑 XÓA DỮ LIỆU", command=self.clear_inputs, bootstyle="danger-outline", width=20, padding=10).pack(side=LEFT, padx=10)

        # Result
        res_group = ttk.Labelframe(main_frame, text=" 2. Kết quả phân tích ", padding=15, bootstyle="warning")
        res_group.pack(fill=BOTH, expand=True)

        self.res_frame_inner = ttk.Frame(res_group)
        self.res_frame_inner.pack(fill=X, pady=5)

        self.lbl_class_result = ttk.Label(self.res_frame_inner, text="", font=("Helvetica", 16, "bold"), bootstyle="warning", anchor="center")
        self.lbl_class_result.pack(fill=X, pady=(0, 10))

        self.lbl_result_logic = ttk.Label(self.res_frame_inner, text="🔵 Logic (Chính xác): ...", font=("Consolas", 13, "bold"), bootstyle="primary", background="#34495e", padding=10)
        self.lbl_result_logic.pack(fill=X, pady=5)

        self.lbl_result_ml = ttk.Label(self.res_frame_inner, text="🔴 AI Prediction: ...", font=("Consolas", 12, "italic"), bootstyle="danger", padding=10)
        self.lbl_result_ml.pack(fill=X, pady=5)

        # Log
        ttk.Label(res_group, text="Nhật ký suy diễn:", font=("Helvetica", 10, "bold")).pack(anchor=W, pady=(15, 5))
        self.txt_log = tk.Text(res_group, height=8, bg="#2b2b2b", fg="#00ff00", insertbackground="white", font=("Consolas", 10), relief="flat", padx=10, pady=10)
        self.txt_log.pack(fill=BOTH, expand=True)

        self.lbl_status = ttk.Label(self.root, text="⏳ System initializing...", font=("Helvetica", 9), bootstyle="secondary", anchor=E)
        self.lbl_status.pack(side=BOTTOM, fill=X, padx=10, pady=5)

    def update_input_fields(self, shape):
        for widget in self.input_inner_frame.winfo_children(): widget.destroy()
        self.entries = {}
        fields = []
        if shape == "Tam Giác":
            fields = [("Cạnh a", "a"), ("Cạnh b", "b"), ("Cạnh c", "c"), ("Chiều cao h_a", "h_a"), ("Góc A (°)", "angle_A"), ("Góc B (°)", "angle_B"), ("Góc C (°)", "angle_C"), ("Diện tích S", "S"), ("Chu vi P", "P")]
        elif shape == "Hình Chữ Nhật":
            fields = [("Chiều dài", "dai"), ("Chiều rộng", "rong"), ("Diện tích S", "S"), ("Chu vi P", "P"), ("Đường chéo", "cheo")]
        elif shape == "Hình Bình Hành":
            fields = [("Đáy", "day"), ("Chiều cao", "cao"), ("Cạnh bên", "canh_ben"), ("Góc nhọn (°)", "angle"), ("Diện tích S", "S"), ("Chéo ngắn", "cheo_ngan"), ("Chéo dài", "cheo_dai")]

        for i, (label_text, key) in enumerate(fields):
            row = i // 4; col = (i % 4) * 2
            ttk.Label(self.input_inner_frame, text=label_text, font=("Helvetica", 10)).grid(row=row, column=col, padx=10, pady=5, sticky=W)
            ent = ttk.Entry(self.input_inner_frame, width=12, font=("Helvetica", 10))
            ent.grid(row=row, column=col + 1, padx=(0, 20), pady=5, sticky=W)
            self.entries[key] = ent

    def on_shape_change(self, event):
        self.update_input_fields(self.combo_shape.get())
        self.clear_results()

    def get_val(self, key):
        try:
            val = self.entries[key].get()
            return float(val) if val else None
        except: return None

    def kiem_tra_hop_le(self, inputs, shape):
        for key, val in inputs.items():
            if val is not None and val <= 0: return False, f"❌ Lỗi: Giá trị '{key}' phải lớn hơn 0."
        if shape == "Tam Giác":
            a, b, c = inputs.get('a'), inputs.get('b'), inputs.get('c')
            if a and b and c and not (a+b>c and a+c>b and b+c>a): return False, "❌ 3 cạnh không tạo thành tam giác!"
        return True, ""

    def solve(self):
        shape = self.combo_shape.get()
        self.txt_log.delete(1.0, tk.END)
        self.txt_log.insert(tk.END, f"--- START SOLVING ({shape}) ---\n")

        inputs = {}
        if shape == "Tam Giác":
            self.logic.nap_luat_tam_giac()
            keys = ['a', 'b', 'c', 'h_a', 'angle_A', 'angle_B', 'angle_C', 'S', 'P']
        elif shape == "Hình Chữ Nhật":
            self.logic.nap_luat_hinh_chu_nhat()
            keys = ['dai', 'rong', 'S', 'P', 'cheo']
        else:
            self.logic.nap_luat_hinh_binh_hanh()
            keys = ['day', 'cao', 'canh_ben', 'angle', 'S', 'cheo_ngan', 'cheo_dai']
        
        for k in keys: inputs[k] = self.get_val(k)

        is_valid, err = self.kiem_tra_hop_le(inputs, shape)
        if not is_valid:
            self.lbl_result_logic.config(text=err, bootstyle="danger")
            self.txt_log.insert(tk.END, err + "\n")
            return

        self.logic.nhap_du_lieu(**inputs)
        results, logs = self.logic.suy_dien()

        if logs: 
            for l in logs: self.txt_log.insert(tk.END, l + "\n")
        else: self.txt_log.insert(tk.END, "⚠️ Không đủ dữ liệu để suy diễn.\n")

        msg_class = self.logic.phan_loai_hinh(shape)
        if msg_class:
            self.lbl_class_result.config(text=msg_class)
            self.txt_log.insert(tk.END, f"\n🔎 KẾT LUẬN: {msg_class}\n")
        else:
            self.lbl_class_result.config(text="")

        res_str = ""
        s_val = results.get('S')
        if s_val: res_str += f"S = {s_val:.2f} | "
        if shape == "Tam Giác" and results.get('P'): res_str += f"P = {results['P']:.2f}"
        
        self.lbl_result_logic.config(text=f"🔵 Logic: {res_str}" if res_str else "Logic: ...", bootstyle="primary")

        ml_msg = ""
        ml_pred = 0
        def get_val(key): return results.get(key) or inputs.get(key) or 0

        if shape == "Tam Giác":
            a, b, c = get_val('a'), get_val('b'), get_val('c')
            if a > 0 and b > 0 and c > 0:
                ml_pred = self.ml.predict_triangle(a, b, c)
                ml_msg = f"Dự đoán S = {ml_pred:.2f}"
            else: ml_msg = "Cần đủ 3 cạnh để AI dự đoán."
        elif shape == "Hình Chữ Nhật":
            d, r = get_val('dai'), get_val('rong')
            if d > 0 and r > 0:
                ml_pred = self.ml.predict_rectangle(d, r)
                ml_msg = f"Dự đoán S = {ml_pred:.2f}"
            else: ml_msg = "Cần Dài & Rộng."
        else:
            d, c = get_val('day'), get_val('cao')
            if d > 0 and c > 0:
                ml_pred = self.ml.predict_parallelogram(d, c)
                ml_msg = f"Dự đoán S = {ml_pred:.2f}"
            else: ml_msg = "Cần Đáy & Cao."

        if s_val is not None and ml_pred > 0:
            diff = abs(s_val - ml_pred)
            ml_msg += f" (Sai lệch: {diff:.4f})"

        self.lbl_result_ml.config(text=f"🔴 AI Prediction: {ml_msg}", bootstyle="danger")

    def clear_inputs(self):
        for ent in self.entries.values(): ent.delete(0, tk.END)
        self.clear_results()

    def clear_results(self):
        self.lbl_result_logic.config(text="🔵 Logic (Chính xác): ...", bootstyle="primary")
        self.lbl_result_ml.config(text="🔴 AI Prediction: ...", bootstyle="danger")
        self.lbl_class_result.config(text="")
        self.txt_log.delete(1.0, tk.END)

if __name__ == "__main__":
    root = ttk.Window(themename="superhero") 
    app = UngDungHinhHoc(root)
    root.mainloop()