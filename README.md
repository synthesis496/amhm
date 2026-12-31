# AMHM

AMHM เป็นโค้ดทดลองจำลองพลวัตของเมทริกซ์ความหนาแน่นแบบ Lindblad ด้วย NumPy และ SciPy พร้อมเครื่องมือคำนวณสถานะ ตัวชี้วัด และลำดับ Fibonacci ผลลัพธ์เป็น **การจำลองเชิงตัวเลข ไม่ใช่ผลการวัด** และยังไม่ได้รับการรับรองว่าอธิบายระบบทางกายภาพจริง

## ติดตั้ง

ต้องใช้ Python 3.9 ขึ้นไป และ `pip`:

```bash
git clone https://github.com/synthesis496/amhm.git
cd amhm
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

ไม่จำเป็นต้องติดตั้งแพ็กเกจ AMHM: รันจากโฟลเดอร์ repository หรือเพิ่มโฟลเดอร์นี้ใน `PYTHONPATH`

## เริ่มใช้งาน

```python
from amhm_product import AMHMProduction

model = AMHMProduction(d=8, gamma=0.1)
state = model.fermison(2)              # เวกเตอร์ฐาน รูปร่าง (8,)
rho0 = model.state_to_density(state)   # เมทริกซ์ความหนาแน่น (8, 8)
trajectory = model.evolve_accurate(rho0, t_end=0.5, n_points=21)
print(model.diagnostics(trajectory[-1]))

model.save("model.json")               # บันทึกเฉพาะพารามิเตอร์ ไม่ใช่ trajectory
restored = AMHMProduction.load("model.json")
```

รันตัวอย่างเพิ่มเติมด้วย `python amhm_demo.py` ตัวอย่างใช้ตัวเลขสุ่มและเวลาที่ใช้ขึ้นกับเครื่อง จึงไม่ควรใช้เป็น benchmark ที่ทำซ้ำได้

## แบบจำลองและพารามิเตอร์

`AMHMProduction(d=64, gamma=0.1, hbar=1.0, tau_0=1.0, C=0.0, beta=1.0, a=-0.1)`:

| พารามิเตอร์ | ความหมายและข้อกำหนด |
|---|---|
| `d` | จำนวนมิติ เป็นจำนวนเต็มอย่างน้อย 5 เนื่องจากตัวดำเนินการใช้ดัชนีถึง 4 |
| `gamma` | อัตรา dissipation จำนวนจริงจำกัดที่ไม่ติดลบ |
| `hbar`, `tau_0` | จำนวนจริงจำกัดที่มากกว่า 0 ใช้ในวิวัฒนาการและนาฬิกา Fibonacci ตามลำดับ |
| `C` | ค่าคงที่ของ mirror เป็นจำนวนจริงจำกัด |
| `a`, `beta` | พารามิเตอร์ของ iteration ใน `limit_cycle` เป็นจำนวนจริงจำกัด |

Hamiltonian `H` มีค่า 1 บนเส้นทแยงมุมติดกัน และ `L = sqrt(gamma) * (|0><2| + |1><3| + |0><4|)` เป็น **jump operator ตัวเดียว** สมการที่ใช้คือ

```text
dρ/dt = -i[H,ρ]/hbar + LρL† - 1/2 {L†L,ρ}
H_eff = H - i*hbar/2 * L†L
```

ดังนั้น `gamma` ถูกนับผ่าน `L` เพียงครั้งเดียว ไม่ได้คูณซ้ำในสมการ การรวมทุก transition ใน `L` ตัวเดียวทำให้มี cross terms ซึ่งต่างจากการใช้ jump operator แยกกัน พารามิเตอร์ `C`, `tau_0`, `a`, `beta` ไม่มีผลต่อสมการ Lindblad นี้

## API หลัก

- `fermison(n)` และ `fermison_batch(indices)` สร้างเวกเตอร์ฐาน โดยดัชนีวนด้วย modulo `d`; `state_to_density` และ `state_batch_to_density` สร้าง outer product โดย **ไม่ normalize** อินพุต
- `evolve_accurate(rho0, t_end, n_points, rtol, atol)` ใช้ `solve_ivp` แบบ RK45 คืน trajectory รูปร่าง `(n_points, d, d)` ตั้งแต่เวลา 0 ถึง `t_end`; เมื่อ `n_points=1` คืนสถานะเริ่มต้น และเมื่อ `t_end=0` คืนสำเนาสถานะเริ่มต้นตามจำนวนจุด
- `evolve_fast(rho0, n_steps, dt)` ใช้ explicit Euler คืนเมทริกซ์สุดท้าย; `evolve_batch(states, ...)` รับเวกเตอร์สถานะ normalized รูปร่าง `(batch, d)`; `evolve_multi_gamma(gammas, rho0, ...)` คืนเมทริกซ์สุดท้ายสำหรับแต่ละ gamma ทั้งสามใช้ Euler และไม่ได้ normalize ผลลัพธ์
- อินพุต `rho0` สำหรับวิวัฒนาการต้องมีรูปร่าง `(d, d)`, มีค่าจำกัด, Hermitian, positive semidefinite และ trace เท่ากับ 1 ภายใน tolerance `1e-10`; จำนวนขั้นต้องไม่ติดลบ และ `dt` ต้องเป็นจำนวนจริงจำกัดที่เป็นบวก
- `purity`, `entropy`, `fermion_number`, `stabilizer`, `trace_distance`, `expected_energy` และ `diagnostics` คำนวณตัวชี้วัด; เมธอดที่ลงท้าย `_batch` รับชุดเมทริกซ์ โดย `fermion_number` คือค่าเฉลี่ยของ parity matrix ไม่ใช่ตัวดำเนินการนับอนุภาคทั่วไป `fidelity(rho, target)` คืนค่า `real(trace(rho @ target))` ซึ่งเป็น overlap ไม่ใช่ Uhlmann fidelity ทั่วไปสำหรับสองสถานะผสม
- `mirror(S) = C - S[::-1]`, `fold(S) = S + mirror(S)` และ `conserve(S)` คือผลรวมของ fold ซึ่งเท่ากับ `len(S) * C` ภายใต้ arithmetic ที่แน่นอน
- `fibonacci_series(n_terms)` เริ่มจาก `0, 1, 1, 2, ...`; `0 <= n_terms <= d` ผลลัพธ์ใช้ Python integers เมื่อค่าเกินขอบเขต int64 ส่วน `fibonacci_ratio` ข้ามตัวหารศูนย์แรก และคืนค่า `n_terms - 2` ค่าเมื่อ `n_terms >= 2` `fib_clock(t)` คืนอาร์เรย์ Gaussian ตามตำแหน่งนาฬิกาแต่ละตำแหน่ง
- `limit_cycle` และ `limit_cycle_batch` ทำ iteration ของ `exp((a + i*beta)*z)` ตามจำนวนขั้น ชื่อเมธอดไม่ได้รับประกันการลู่เข้าหรือการเกิด limit cycle
- `heff_eigenvalues`, `spectral_gap` และ `spectral_abscissa` ใช้ eigenvalues ของ `H_eff` ไม่ใช่ Liouvillian: gap คือผลต่างของส่วนจริงสองค่าต่ำสุด และ abscissa คือส่วนจริงสูงสุด
- `clone(**overrides)` สร้าง instance ใหม่; `reconfigure(**overrides)` อัปเดต instance เดิมหลังตรวจสอบพารามิเตอร์สำเร็จ

`amhm_core.py` เป็น implementation เบื้องต้นแยกจาก `AMHMProduction` และไม่มี API สำหรับวิวัฒนาการหรือบันทึกสถานะ ตัวอย่างและการทดสอบใช้ `amhm_product.py`

## ข้อจำกัดเชิงตัวเลขและความปลอดภัย

- Euler อาจไม่รักษา positive semidefinite แม้ trace จะใกล้ 1 โดยเฉพาะเมื่อ `dt` ใหญ่หรือจำลองนาน RK45 ก็มี numerical error ควรตรวจ `diagnostics` (โดยเฉพาะ `min_eigenvalue`, `trace_error`, `hermiticity_error`) และเปรียบเทียบผลเมื่อปรับ `dt` หรือ tolerances ก่อนนำไปใช้
- เมทริกซ์ความหนาแน่นใช้หน่วยความจำอย่างน้อย O(`d²`) ต่อสถานะ; batch, การตรวจ eigenvalue และ dense spectral operations อาจใช้ทรัพยากรมาก ไม่ควรรับมิติหรือขนาดงานจากผู้ใช้ที่ไม่น่าเชื่อถือโดยไม่มีการจำกัดทรัพยากรเพิ่มเติม
- Fibonacci clock และ ratio ใช้ floating point จึงสูญเสียความละเอียดสำหรับดัชนีสูง แม้ `fibonacci_series` จะคืนจำนวนเต็มที่แน่นอน
- `save` และ `load` ใช้ JSON สำหรับ configuration เท่านั้น และตรวจสอบชื่อฟิลด์และค่าเมื่อโหลด **ไม่รองรับไฟล์ pickle เดิม**: pickle สามารถรันโค้ดได้เมื่อโหลด อย่าโหลดไฟล์ pickle ที่ไม่น่าเชื่อถือ หากต้องย้ายข้อมูล ให้สร้าง JSON ใหม่จากค่าพารามิเตอร์ที่ตรวจสอบแล้ว ไม่ควร unpickle เพื่อแปลงไฟล์
- JSON ไม่ได้ให้การยืนยันแหล่งที่มาหรือจำกัดขนาดไฟล์ ผู้เรียกต้องควบคุมสิทธิ์ไฟล์และขนาดอินพุตตามบริบทใช้งาน

## ทดสอบ

```bash
python -m pip install pytest
python -m pytest -q amhm_test.py
```

การทดสอบตรวจ invariants ทางคณิตศาสตร์ ความสอดคล้องระหว่างวิธีวิวัฒนาการ การตรวจอินพุต และการบันทึก/โหลด JSON ไม่ใช่หลักฐานยืนยันแบบจำลองทางฟิสิกส์

## สัญญาอนุญาต

GNU Affero General Public License v3.0 ดูรายละเอียดใน [LICENSE](LICENSE)
