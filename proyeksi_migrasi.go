// Tubes AKA - Aliyyah & Marchella
// Proyeksi distribusi penduduk dengan matriks migrasi: P(T) = M^T x P
// Perkalian matriks: ITERATIF (standar) O(n^3)  vs  REKURSIF (Strassen) O(n^log2(7))
//
// Program ini menjalankan server web lokal, lalu otomatis membuka browser.
// Seluruh perhitungan (iteratif & Strassen) dijalankan oleh kode Go di bawah ini,
// hasilnya ditampilkan di halaman web (bukan di terminal).
//
// Jalankan di terminal VS Code:   go run proyeksi_migrasi.go
// Berhenti: tekan Ctrl+C di terminal.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math/rand"
	"net"
	"net/http"
	"os/exec"
	"runtime"
	"time"
)

const K = 6 // jumlah wilayah (provinsi di Pulau Jawa)
const N = 8 // ukuran matriks setelah padding identitas (pangkat 2, syarat Strassen)

const maxBench = 2048 // ukuran matriks terbesar untuk benchmark

// Matrix: matriks persegi n x n, disimpan sebagai slice 2 dimensi
type Matrix [][]float64

func NewMatrix(n int) Matrix {
	m := make(Matrix, n)
	data := make([]float64, n*n)
	for i := range m {
		m[i] = data[i*n : (i+1)*n : (i+1)*n]
	}
	return m
}

// memastikan m berbentuk persegi n x n dengan n > 0
func isValidSquareMatrix(m [][]float64, n int) bool {
	if n <= 0 || len(m) != n {
		return false
	}
	for i := 0; i < n; i++ {
		if len(m[i]) != n {
			return false
		}
	}
	return true
}

// Tipe fungsi perkalian matriks: C = A x B (n x n)
type kali func(A, B Matrix) (Matrix, error)

// ---------- ALGORITMA ITERATIF: perkalian matriks standar ----------
// Operasi dasar: perkalian skalar A[i][k]*B[k][j]
// C(n) = sum_i sum_j sum_k 1 = n*n*n = n^3  ->  O(n^3)
func multiplyIterative(A, B [][]float64) ([][]float64, error) {
	n := len(A)
	if !isValidSquareMatrix(A, n) || !isValidSquareMatrix(B, n) {
		return nil, errors.New("matriks A dan B harus berbentuk persegi n x n dengan n > 0")
	}

	C := make([][]float64, n)
	for i := 0; i < n; i++ {
		C[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			sum := 0.0
			for k := 0; k < n; k++ {
				sum += A[i][k] * B[k][j]
			}
			C[i][j] = sum
		}
	}
	return C, nil
}

// StandardMultiply: perkalian standar yang dipakai Strassen pada kasus n <= threshold.
// Isinya sama dengan multiplyIterative (tiga loop bersarang).
func StandardMultiply(a, b Matrix) Matrix {
	c, err := multiplyIterative(a, b)
	if err != nil {
		panic(err)
	}
	return c
}

// ---------- ALGORITMA REKURSIF: Strassen, n = 2^k ----------
// C(1) = 1, C(n) = 7*C(n/2)  ->  C(n) = 7^(log2 n) = n^log2(7)  ->  O(n^log2(7))
func addMatrix(a, b Matrix) Matrix {
	n := len(a)
	c := NewMatrix(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			c[i][j] = a[i][j] + b[i][j]
		}
	}
	return c
}

func subMatrix(a, b Matrix) Matrix {
	n := len(a)
	c := NewMatrix(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			c[i][j] = a[i][j] - b[i][j]
		}
	}
	return c
}

func StrassenMultiply(a, b Matrix, threshold int) Matrix {
	n := len(a)
	if threshold < 1 {
		threshold = 1
	}

	// Base case
	if n == 1 {
		c := NewMatrix(1)
		c[0][0] = a[0][0] * b[0][0]
		return c
	}
	if n <= threshold {
		return StandardMultiply(a, b)
	}

	// Divide: pecah A dan B menjadi 4 kuadran berukuran (n/2) x (n/2)
	half := n / 2
	a11, a12, a21, a22 := NewMatrix(half), NewMatrix(half), NewMatrix(half), NewMatrix(half)
	b11, b12, b21, b22 := NewMatrix(half), NewMatrix(half), NewMatrix(half), NewMatrix(half)
	for i := 0; i < half; i++ {
		copy(a11[i], a[i][:half])
		copy(a12[i], a[i][half:])
		copy(a21[i], a[i+half][:half])
		copy(a22[i], a[i+half][half:])
		copy(b11[i], b[i][:half])
		copy(b12[i], b[i][half:])
		copy(b21[i], b[i+half][:half])
		copy(b22[i], b[i+half][half:])
	}

	// Conquer: 7 perkalian rekursif Strassen (P1 .. P7)
	p1 := StrassenMultiply(addMatrix(a11, a22), addMatrix(b11, b22), threshold)
	p2 := StrassenMultiply(addMatrix(a21, a22), b11, threshold)
	p3 := StrassenMultiply(a11, subMatrix(b12, b22), threshold)
	p4 := StrassenMultiply(a22, subMatrix(b21, b11), threshold)
	p5 := StrassenMultiply(addMatrix(a11, a12), b22, threshold)
	p6 := StrassenMultiply(subMatrix(a21, a11), addMatrix(b11, b12), threshold)
	p7 := StrassenMultiply(subMatrix(a12, a22), addMatrix(b21, b22), threshold)

	// Combine: susun 4 kuadran hasil lalu gabungkan menjadi matriks n x n
	c11 := addMatrix(subMatrix(addMatrix(p1, p4), p5), p7)
	c12 := addMatrix(p3, p5)
	c21 := addMatrix(p2, p4)
	c22 := addMatrix(addMatrix(subMatrix(p1, p2), p3), p6)

	c := NewMatrix(n)
	for i := 0; i < half; i++ {
		copy(c[i][:half], c11[i])
		copy(c[i][half:], c12[i])
		copy(c[i+half][:half], c21[i])
		copy(c[i+half][half:], c22[i])
	}
	return c
}

// Strassen untuk n sembarang: jika n bukan pangkat 2, matriks diperluas
// (padding nol) ke pangkat 2 terdekat, lalu hasilnya dipotong kembali ke n x n.
func strassenAny(A, B Matrix, threshold int) (Matrix, error) {
	n := len(A)
	if !isValidSquareMatrix(A, n) || !isValidSquareMatrix(B, n) {
		return nil, errors.New("matriks A dan B harus berbentuk persegi n x n dengan n > 0")
	}
	P := 1
	for P < n {
		P *= 2
	}
	if P == n {
		return StrassenMultiply(A, B, threshold), nil
	}
	PA, PB := NewMatrix(P), NewMatrix(P)
	for i := 0; i < n; i++ {
		copy(PA[i], A[i])
		copy(PB[i], B[i])
	}
	PC := StrassenMultiply(PA, PB, threshold)
	C := NewMatrix(n)
	for i := 0; i < n; i++ {
		copy(C[i], PC[i][:n])
	}
	return C, nil
}

// ---------- C(n) = jumlah perkalian skalar, dari rumus hasil analisis ----------
// Iteratif : n^3
// Strassen : 7^log2(P) untuk threshold = 1, dengan P = pangkat 2 terdekat >= n.
// Jika threshold > 1, submatriks berukuran <= threshold dikerjakan cara standar
// (s^3 perkalian), sehingga C(s) = s^3 pada daun rekursi.
func cIteratif(n int) int64 {
	return int64(n) * int64(n) * int64(n)
}

func cStrassen(n, threshold int) int64 {
	if threshold < 1 {
		threshold = 1
	}
	P := 1
	for P < n {
		P *= 2
	}
	var rec func(s int) int64
	rec = func(s int) int64 {
		if s == 1 {
			return 1
		}
		if s <= threshold {
			return cIteratif(s)
		}
		return 7 * rec(s/2)
	}
	return rec(P)
}

// ---------- Pengukuran running time ----------
func acak(n int) Matrix {
	A := NewMatrix(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			A[i][j] = rand.Float64()
		}
	}
	return A
}

// Mengembalikan waktu rata-rata satu eksekusi (ms). Jika satu eksekusi terlalu
// cepat untuk diukur, diulang +-30 ms lalu dirata-rata.
func ukur(mul kali, n int) (float64, error) {
	A, B := acak(n), acak(n)

	t0 := time.Now()
	if _, err := mul(A, B); err != nil {
		return 0, err
	}
	satu := time.Since(t0)

	if satu >= 20*time.Millisecond {
		return float64(satu.Nanoseconds()) / 1e6, nil
	}
	r := int(30 * time.Millisecond / (satu + time.Microsecond))
	if r < 2 {
		r = 2
	}
	if r > 100000 {
		r = 100000
	}
	t0 = time.Now()
	for i := 0; i < r; i++ {
		if _, err := mul(A, B); err != nil {
			return 0, err
		}
	}
	return float64(time.Since(t0).Nanoseconds()) / 1e6 / float64(r), nil
}

// ---------- API untuk halaman web ----------
type reqProyeksi struct {
	Alg       string      `json:"alg"`       // "iter" atau "rec"
	T         int         `json:"T"`         // jumlah periode
	M         [][]float64 `json:"M"`         // matriks migrasi 6x6
	P0        []float64   `json:"P0"`        // populasi awal
	Threshold int         `json:"threshold"` // ambang Strassen (1 = murni)
}

type resProyeksi struct {
	Out []float64 `json:"out"`
	Ms  float64   `json:"ms"`
	C   int64     `json:"c"`
}

type reqBench struct {
	Sizes     []int `json:"sizes"`
	Threshold int   `json:"threshold"`
}

type pengukuran struct {
	T float64 `json:"t"` // waktu (ms)
	C int64   `json:"c"` // jumlah perkalian skalar
}

type barisBench struct {
	N int        `json:"n"`
	A pengukuran `json:"a"` // iteratif
	B pengukuran `json:"b"` // Strassen
}

func jawabJSON(w http.ResponseWriter, v interface{}) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(v); err != nil {
		http.Error(w, "gagal menyusun hasil: "+err.Error(), http.StatusInternalServerError)
	}
}

// P(T) = M^T x P0 dengan T kali perkalian matriks 8x8 (M 6x6 diperluas identitas)
func hProyeksi(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "gunakan POST", http.StatusMethodNotAllowed)
		return
	}
	var q reqProyeksi
	if err := json.NewDecoder(r.Body).Decode(&q); err != nil {
		http.Error(w, "JSON tidak valid", http.StatusBadRequest)
		return
	}
	if q.T < 1 || q.T > 5000 || len(q.M) != K || len(q.P0) != K {
		http.Error(w, "data tidak valid", http.StatusBadRequest)
		return
	}
	for _, baris := range q.M {
		if len(baris) != K {
			http.Error(w, "matriks M harus 6x6", http.StatusBadRequest)
			return
		}
	}
	thr := q.Threshold
	if thr < 1 {
		thr = 1
	}
	var mul kali
	switch q.Alg {
	case "iter":
		mul = func(a, b Matrix) (Matrix, error) { return multiplyIterative(a, b) }
	case "rec":
		mul = func(a, b Matrix) (Matrix, error) { return StrassenMultiply(a, b, thr), nil }
	default:
		http.Error(w, "alg harus iter atau rec", http.StatusBadRequest)
		return
	}

	A := NewMatrix(N)
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			if i < K && j < K {
				A[i][j] = q.M[i][j]
			} else if i == j {
				A[i][j] = 1
			}
		}
	}
	R := NewMatrix(N)
	for i := 0; i < N; i++ {
		R[i][i] = 1
	}

	t0 := time.Now()
	for t := 1; t <= q.T; t++ {
		var err error
		R, err = mul(A, R)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
	}
	ms := float64(time.Since(t0).Nanoseconds()) / 1e6

	out := make([]float64, K)
	for i := 0; i < K; i++ {
		s := 0.0
		for j := 0; j < K; j++ {
			s += R[i][j] * q.P0[j]
		}
		out[i] = s
	}
	c := cIteratif(N)
	if q.Alg == "rec" {
		c = cStrassen(N, thr)
	}
	jawabJSON(w, resProyeksi{Out: out, Ms: ms, C: c * int64(q.T)})
}

// Benchmark: waktu dan C(n) kedua algoritma untuk tiap ukuran n
func hBench(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "gunakan POST", http.StatusMethodNotAllowed)
		return
	}
	var q reqBench
	if err := json.NewDecoder(r.Body).Decode(&q); err != nil {
		http.Error(w, "JSON tidak valid", http.StatusBadRequest)
		return
	}
	if len(q.Sizes) == 0 || len(q.Sizes) > 30 {
		http.Error(w, "ukuran tidak valid", http.StatusBadRequest)
		return
	}
	thr := q.Threshold
	if thr < 1 {
		thr = 1
	}
	iter := func(a, b Matrix) (Matrix, error) { return multiplyIterative(a, b) }
	rec := func(a, b Matrix) (Matrix, error) { return strassenAny(a, b, thr) }

	hasil := make([]barisBench, 0, len(q.Sizes))
	for _, n := range q.Sizes {
		if n < 1 || n > maxBench {
			http.Error(w, fmt.Sprintf("n harus 1 sampai %d", maxBench), http.StatusBadRequest)
			return
		}
		ta, err := ukur(iter, n)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		tb, err := ukur(rec, n)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		hasil = append(hasil, barisBench{
			N: n,
			A: pengukuran{T: ta, C: cIteratif(n)},
			B: pengukuran{T: tb, C: cStrassen(n, thr)},
		})
	}
	jawabJSON(w, hasil)
}

func hHalaman(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write([]byte(halaman))
}

func bukaBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	if err := cmd.Start(); err != nil {
		fmt.Println("Browser tidak terbuka otomatis, buka manual:", url)
	}
}

func main() {
	// port 8080; jika sedang dipakai program lain, pakai port bebas acak
	ln, err := net.Listen("tcp", "127.0.0.1:8080")
	if err != nil {
		ln, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			log.Fatal(err)
		}
	}
	url := "http://" + ln.Addr().String()

	mux := http.NewServeMux()
	mux.HandleFunc("/", hHalaman)
	mux.HandleFunc("/api/proyeksi", hProyeksi)
	mux.HandleFunc("/api/bench", hBench)

	fmt.Println("Tubes AKA berjalan di", url)
	fmt.Println("Browser dibuka otomatis. Tekan Ctrl+C untuk menghentikan server.")
	go func() {
		time.Sleep(300 * time.Millisecond)
		bukaBrowser(url)
	}()
	log.Fatal(http.Serve(ln, mux))
}

// ---------- Halaman web (ditanam di dalam program) ----------
const halaman = `<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tubes AKA - Aliyyah &amp; Marchella | Proyeksi Migrasi Penduduk</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--tx:#1f2328;--mut:#656d76;--bd:#d8dce0;--a:#2563eb;--b:#dc2626}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--card:#1e2125;--tx:#e6e8ea;--mut:#9aa3ab;--bd:#33383d;--a:#60a5fa;--b:#f87171}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:24px 16px 8px;max-width:920px;margin:auto}
h1{font-size:22px;margin:0 0 4px}
header p{margin:0;color:var(--mut)}
main{max-width:920px;margin:auto;padding:8px 16px 24px;display:grid;gap:16px}
section{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px}
h2{font-size:16px;margin:0 0 10px}
.row{display:flex;flex-wrap:wrap;gap:14px;align-items:end}
label{display:block;font-size:13px;color:var(--mut);margin-bottom:3px}
input[type=number],input[type=text],select{padding:7px 9px;border:1px solid var(--bd);border-radius:6px;background:var(--bg);color:var(--tx);font:inherit}
.radios label{display:inline-flex;gap:5px;align-items:center;color:var(--tx);margin-right:14px;font-size:15px}
button{background:var(--a);color:#fff;border:0;border-radius:6px;padding:8px 16px;font:inherit;cursor:pointer}
button:disabled{opacity:.6}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid var(--bd);padding:6px 10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{background:var(--bg)}
canvas{width:100%;height:320px;display:block}
.note{font-size:13px;color:var(--mut);margin:8px 0 0}
.leg span{display:inline-block;width:12px;height:12px;border-radius:2px;margin:0 4px 0 12px;vertical-align:-1px}
pre{margin:0 0 10px;overflow-x:auto;font-size:13px;background:var(--bg);padding:10px;border-radius:6px}
.box{background:var(--bg);border-radius:8px;padding:10px 14px;margin-top:10px;font-size:14px}
.box ul{margin:6px 0 0;padding-left:20px}
footer{max-width:920px;margin:auto;padding:0 16px 32px;font-size:13px;color:var(--mut)}
</style>
</head>
<body>
<header>
  <div style="font-size:13px;color:var(--a);font-weight:600;letter-spacing:.04em;margin-bottom:4px">TUBES AKA &middot; ALIYYAH &amp; MARCHELLA</div>
  <h1>Proyeksi Distribusi Penduduk dengan Perkalian Matriks</h1>
  <p>Perkalian matriks standar iteratif O(n³) vs Strassen rekursif O(n^log₂7) &middot; seluruh perhitungan dijalankan oleh program Go</p>
</header>
<main>
  <section>
    <h2>0. Studi Kasus</h2>
    <p style="margin:0 0 6px">Perpindahan penduduk antarprovinsi mengubah distribusi penduduk dari waktu ke waktu. Dari data BPS (arus migrasi risen antarprovinsi, Long Form SP2020) dibentuk <b>matriks migrasi M</b>, yaitu proporsi penduduk tiap provinsi yang pindah ke provinsi lain dalam 5 tahun. Distribusi penduduk periode berikutnya dihitung dengan <b>P(t+1) = M × P(t)</b>, dan setelah T periode dengan <b>P(T) = M<sup>T</sup> × P</b>.</p>
    <p style="margin:0">Menghitung M<sup>T</sup> membutuhkan perkalian matriks. Masalah yang dibandingkan: <b>perkalian matriks standar secara iteratif O(n³)</b> melawan <b>Strassen secara rekursif O(n<sup>log₂7</sup>)</b> dari sisi jumlah operasi dan running time.</p>
  </section>

  <section>
    <h2>1. Data Wilayah &amp; Matriks Migrasi</h2>
    <p class="note" style="margin:0 0 8px">Sumber: BPS, <i>Statistik Migrasi Indonesia Hasil Long Form Sensus Penduduk 2020</i>, Tabel 5.3 (arus migrasi risen antarprovinsi, L+P, jiwa). Enam provinsi di Pulau Jawa. Satu periode proyeksi = 5 tahun. Nilai dapat diubah.</p>
    <div class="scroll"><table id="tIn"></table></div>
    <div class="row" style="margin-top:10px"><button id="apply">Terapkan Data &amp; Bentuk Matriks M</button></div>
    <p class="note" id="warn"></p>
    <h2 style="margin-top:14px">Matriks Migrasi M (kolom = asal, baris = tujuan)</h2>
    <div class="scroll"><table id="tM"></table></div>
    <p class="note">M[j][i] = migran i&rarr;j / penduduk 5+ tahun asal i. M[i][i] = 1 &minus; total proporsi keluar ke lima provinsi lain (migrasi ke luar Jawa tidak dimodelkan).</p>
  </section>

  <section>
    <h2>2. Pilih Algoritma &amp; Hitung Proyeksi</h2>
    <div class="row">
      <div class="radios"><label style="margin-bottom:6px">Algoritma (juga menentukan tampilan tabel &amp; grafik di bawah)</label>
        <label><input type="radio" name="mode" value="iter" checked> Iteratif (standar)</label>
        <label><input type="radio" name="mode" value="rec"> Rekursif (Strassen)</label>
        <label><input type="radio" name="mode" value="both"> Keduanya</label>
      </div>
      <div><label for="T">Jumlah periode T (proyeksi = M<sup>T</sup> × P)</label><input type="number" id="T" value="10" min="1" max="5000" style="width:110px"></div>
      <div><label for="thr">Ambang Strassen (threshold)</label><input type="number" id="thr" value="1" min="1" max="2048" style="width:110px" title="Strassen berhenti memecah dan memakai perkalian standar jika n &le; ambang. 1 = Strassen murni."></div>
      <button id="run">Hitung Proyeksi</button>
    </div>
    <p class="note">Matriks M (6×6) diperluas menjadi 8×8 (padding identitas) agar ukurannya pangkat 2, lalu M<sup>T</sup> dihitung dengan T kali perkalian matriks memakai algoritma terpilih. Iteratif memakai fungsi <code>multiplyIterative</code> dan rekursif memakai <code>StrassenMultiply(a, b, threshold)</code>. Ambang 1 berarti Strassen murni (memecah sampai 1×1); ambang &gt; 1 berarti submatriks berukuran ≤ ambang dikerjakan dengan perkalian standar.</p>
    <p class="note" id="runInfo"></p>
    <div class="scroll"><table id="tRes"></table></div>
  </section>

  <section>
    <h2>3. Perbandingan Running Time</h2>
    <div class="row">
      <div style="flex:1;min-width:240px"><label for="sizes">Input size: ukuran matriks n×n (bilangan bulat 1–2048, boleh satu angka saja atau beberapa dipisah koma; dengan ambang 1, n = 512 butuh sekitar 10 detik, n = 1024 sekitar 1,5 menit, n = 2048 bisa belasan menit; ambang lebih besar mis. 64 jauh lebih cepat)</label>
        <input type="text" id="sizes" style="width:100%" value="2,4,8,16,32,64,128"></div>
      <div><label for="thrB">Ambang Strassen</label><input type="number" id="thrB" value="1" min="1" max="2048" style="width:110px"></div>
      <button id="bench">Jalankan Benchmark</button>
    </div>
    <p class="note">Kedua algoritma dijalankan pada matriks acak n×n, lalu hasilnya ditampilkan sesuai pilihan di bagian 2 (iteratif saja, rekursif saja, atau keduanya). Waktu = rata-rata beberapa kali eksekusi. C(n) = jumlah perkalian skalar (operasi dasar). Jika n bukan pangkat 2, matriks untuk Strassen diperluas dengan nol ke pangkat 2 terdekat N, sehingga C(n) Strassen = 7^log₂N (misalnya n = 100 diperluas ke N = 128). Dengan ambang 1 (Strassen murni) C(n) = 7<sup>log₂N</sup>; dengan ambang &gt; 1, daun rekursi memakai perkalian standar s³ sehingga C(n) = 7<sup>level</sup> · s³.</p>
    <div class="scroll" style="margin-top:8px"><table id="tBench"></table></div>
  </section>

  <section>
    <h2>4. Grafik &amp; Penjelasannya</h2>
    <div class="row" style="margin-bottom:8px">
      <div><label for="metric">Sumbu Y</label><select id="metric"><option value="t">Waktu (ms)</option><option value="c">Jumlah perkalian C(n)</option></select></div>
          </div>
    <div class="leg" id="leg"></div>
    <canvas id="cv"></canvas>
    <div class="box" id="jelas"></div>
    <div class="box">
      <b>Mengapa ada dua pilihan Sumbu Y?</b>
      <ul>
        <li><b>Waktu (ms)</b> = hasil pengukuran nyata di komputer Anda. Nilainya dipengaruhi perangkat, browser, alokasi memori, dan overhead rekursi, sehingga bisa berbeda antar komputer.</li>
        <li><b>Jumlah perkalian C(n)</b> = banyaknya operasi dasar yang dieksekusi. Nilainya sama di komputer mana pun dan persis mengikuti rumus analisis: n³ untuk iteratif dan 7<sup>log₂n</sup> untuk Strassen. Inilah yang membuktikan Big O. Waktu adalah bukti praktisnya.</li>
      </ul>
      
    </div>
  </section>

  <section>
    <h2>5. Analisis Kompleksitas</h2>
    <pre>function MatKaliIteratif(A, B)
  comment Return C = A x B (n x n), cara standar
  n ← panjang A
  if A atau B bukan matriks persegi n x n then return error
  for i ← 0 to n-1 do
    for j ← 0 to n-1 do
      C[i][j] ← 0
      for k ← 0 to n-1 do
        C[i][j] ← C[i][j] + A[i][k] * B[k][j]
  return C</pre>
    <p style="margin:0 0 6px"><b>Ukuran input:</b> n (ukuran matriks). <b>Operasi dasar:</b> perkalian skalar A[i][k] * B[k][j].</p>
    <p style="margin:0 0 12px"><b>Iteratif:</b> C(n) = Σ<sub>i=0..n-1</sub> Σ<sub>j=0..n-1</sub> Σ<sub>k=0..n-1</sub> 1 = n · n · n = n³ ∈ <b>O(n³)</b>.</p>
    <pre>function Strassen(A, B, threshold)
  comment Return C = A x B, n = 2^k, threshold >= 1
  if n = 1 return A[0][0] * B[0][0]
  else if n <= threshold return MatKaliIteratif(A, B)
  else
    bagi A dan B menjadi 4 submatriks (n/2 x n/2)
    M1 ← Strassen(A11+A22, B11+B22, n/2)
    M2 ← Strassen(A21+A22, B11,     n/2)
    M3 ← Strassen(A11,     B12-B22, n/2)
    M4 ← Strassen(A22,     B21-B11, n/2)
    M5 ← Strassen(A11+A12, B22,     n/2)
    M6 ← Strassen(A21-A11, B11+B12, n/2)
    M7 ← Strassen(A12-A22, B21+B22, n/2)
    C11 ← M1+M4-M5+M7    C12 ← M3+M5
    C21 ← M2+M4          C22 ← M1-M2+M3+M6
    return gabungan C11, C12, C21, C22</pre>
    <p style="margin:0 0 6px"><b>Rekursif</b> (analisis untuk ambang = 1, yaitu Strassen murni): C(1) = 1 dan C(n) = 7·C(n/2) untuk n &gt; 1. Misalkan n = 2<sup>k</sup>:</p>
    <p style="margin:0 0 6px">C(2<sup>k</sup>) = 7·C(2<sup>k-1</sup>) = 7²·C(2<sup>k-2</sup>) = … = 7<sup>i</sup>·C(2<sup>k-i</sup>) = 7<sup>k</sup>·C(1) = 7<sup>log₂ n</sup> = n<sup>log₂ 7</sup> ≈ n<sup>2,807</sup> ∈ <b>O(n<sup>log₂7</sup>)</b>.</p>
    <p style="margin:0">Penjumlahan matriks pada Strassen (18 kali, ukuran n/2) berbiaya O(n²) per tingkat, sehingga kelas totalnya tetap O(n<sup>log₂7</sup>). Karena log₂7 &lt; 3, Strassen tumbuh lebih lambat daripada cara standar untuk n yang besar. Jika ambang s &gt; 1, rekursi berhenti di ukuran s dan daun dikerjakan cara standar: C(n) = 7<sup>log₂(n/s)</sup> · s³, yang tetap tumbuh sebagai O(n<sup>log₂7</sup>) untuk s tetap, tetapi dengan konstanta jauh lebih kecil.</p>
  </section>
  <section>
    <h2>6. Keterkaitan Topik Tugas Besar, Big O, dan Website</h2>
    <p style="margin:0 0 8px"><b>Judul:</b> membentuk matriks migrasi penduduk antar wilayah dari data BPS dan menghitung proyeksi distribusi penduduk periode berikutnya dengan perkalian matriks. <b>Topik algoritma:</b> perkalian matriks standar (iteratif, O(n³)) vs Strassen (rekursif, O(n^log₂7)).</p>
    <ol style="margin:0 0 8px;padding-left:20px">
      <li><b>Data → matriks M (bagian 1).</b> Arus migrasi risen antarprovinsi dari BPS (Tabel 5.3) dibagi penduduk asal menjadi matriks M, dengan M[j][i] = proporsi penduduk provinsi i yang pindah ke j.</li>
      <li><b>Proyeksi = perkalian matriks (bagian 2).</b> Distribusi penduduk T periode ke depan adalah P(T) = M<sup>T</sup> × P. Menghitung M<sup>T</sup> berarti mengalikan matriks berulang kali, sehingga biaya proyeksi ditentukan oleh algoritma perkalian matriks yang dipilih.</li>
      <li><b>Ukuran input dan operasi dasar.</b> Ukuran input n = dimensi matriks (n × n), operasi dasar = perkalian skalar A[i][k] × B[k][j].</li>
      <li><b>Dua algoritma, dua kelas Big O (bagian 5).</b> Iteratif: tiga loop bersarang, C(n) = n·n·n = n³ ∈ O(n³). Rekursif Strassen: 7 pemanggilan rekursif pada submatriks n/2, C(n) = 7C(n/2), diselesaikan dengan substitusi n = 2<sup>k</sup> menjadi 7<sup>k</sup> = n<sup>log₂7</sup> ≈ n<sup>2,81</sup> ∈ O(n<sup>log₂7</sup>).</li>
      <li><b>Pembuktian dengan website (bagian 3 dan 4).</b> Benchmark mengukur C(n) dan waktu pada berbagai n. Kolom C(n) harus sama dengan rumus (n³ dan 7<sup>log₂n</sup>), dan grafik menunjukkan pertumbuhan kedua algoritma terhadap n.</li>
    </ol>
    <p style="margin:0 0 6px"><b>Kesimpulan yang bisa diambil:</b> dari sisi jumlah operasi, Strassen lebih baik (n<sup>2,81</sup> &lt; n³) dan selisihnya makin besar saat n membesar. Dari sisi waktu nyata, Strassen versi murni lebih lambat pada n kecil karena konstanta dan overhead rekursinya besar. Big O hanya menggambarkan laju pertumbuhan untuk n besar, bukan kecepatan pada n kecil.</p>
    <p style="margin:0"><b>Relevansi ke proyeksi migrasi:</b> matriks migrasi provinsi hanya berukuran kecil (6×6, diperluas 8×8), sehingga cara standar sudah cukup cepat. Perbedaan Big O baru terasa bila wilayahnya sangat banyak, misalnya ratusan kabupaten/kota, yaitu ketika n mencapai ratusan atau ribuan.</p>
  </section>
</main>
<footer>Tugas Besar Analisis Kompleksitas Algoritma &middot; Aliyyah &amp; Marchella</footer>


<script>
// ===== DATA BPS (Statistik Migrasi Indonesia, LF SP2020) =====
const names=["DKI Jakarta", "Jawa Barat", "Jawa Tengah", "DI Yogyakarta", "Jawa Timur", "Banten"];
const K=names.length;
const POP=[10679951, 49405808, 37032410, 3761870, 41149974, 12251985];   // populasi awal (jiwa)
const BASE=[10466217, 45240209, 33987051, 3434758, 38282735, 11200514]; // penduduk 5+ tahun asal (total kolom Tabel 5.3)
const FB=[[9668748, 339634, 188939, 15291, 31387, 103105], [76296, 44733640, 173999, 24533, 36330, 52798], [48201, 123205, 33575160, 59708, 47761, 29622], [3861, 8554, 49606, 3334109, 5859, 3894], [16879, 32723, 63399, 15873, 38001781, 9152], [22916, 71956, 65752, 9332, 11700, 10968045]];      // FB[i][j] = migran asal i -> tujuan j (Tabel 5.3)
let M=[],P0=[],B0=[],series=null,thrUsed=1;
const $=id=>document.getElementById(id);
const f=(x,d=0)=>x.toLocaleString('id-ID',{maximumFractionDigits:d,minimumFractionDigits:d});
function tbl(el,head,rows){el.innerHTML="<tr>"+head.map(h=>"<th>"+h+"</th>").join("")+"</tr>"+rows.map(r=>"<tr>"+r.map(c=>"<td>"+c+"</td>").join("")+"</tr>").join("");}
const mode=()=>document.querySelector('input[name=mode]:checked').value;


// ===== Komunikasi ke server Go: algoritma iteratif & rekursif dijalankan di Go =====
async function api(url,body){
  const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!r.ok)throw new Error(await r.text());
  return r.json();}

// ===== Data & matriks migrasi =====
function buildInputs(F){
  let h="<tr><th>Asal \\ Tujuan</th>"+names.map(n=>"<th>"+n+"</th>").join("")+"<th>Populasi awal</th><th>Penduduk 5+ asal</th></tr>";
  for(let i=0;i<K;i++){
    h+="<tr><td>"+names[i]+"</td>";
    for(let j=0;j<K;j++){
      if(i===j){h+="<td>-</td>";continue;}
      h+='<td><input type="number" min="0" style="width:84px" data-i="'+i+'" data-j="'+j+'" value="'+F[i][j]+'"></td>';}
    h+='<td><input type="number" min="1" style="width:100px" data-p="'+i+'" value="'+POP[i]+'"></td>';
    h+='<td><input type="number" min="1" style="width:100px" data-b="'+i+'" value="'+BASE[i]+'"></td></tr>';}
  $("tIn").innerHTML=h;}
function applyData(){
  const F=Array.from({length:K},()=>Array(K).fill(0));
  document.querySelectorAll("#tIn input").forEach(el=>{
    if(el.dataset.p!==undefined){P0[+el.dataset.p]=parseFloat(el.value)||1;return;}
    if(el.dataset.b!==undefined){B0[+el.dataset.b]=parseFloat(el.value)||1;return;}
    F[+el.dataset.i][+el.dataset.j]=parseFloat(el.value)||0;});
  M=Array.from({length:K},()=>Array(K).fill(0));
  for(let i=0;i<K;i++){let out=0;
    for(let j=0;j<K;j++)if(i!==j){M[j][i]=F[i][j]/B0[i];out+=M[j][i];}
    M[i][i]=1-out;}
  tbl($("tM"),["Tujuan \\ Asal",...names],names.map((n,j)=>[n,...M[j].map(v=>f(v,5))]));
  $("warn").textContent="Total penduduk awal: "+f(P0.reduce((a,b)=>a+b,0))+" jiwa.";
  $("runInfo").textContent="";$("tRes").innerHTML="";}

// ===== Proyeksi: P(T) = M^T x P0, dihitung oleh Go (T kali perkalian matriks 8x8) =====
const thrVal=id=>Math.max(1,Math.min(2048,parseInt($(id).value)||1));
function proyeksi(alg,T){return api("/api/proyeksi",{alg,T,M,P0,threshold:thrVal("thr")});}
$("run").onclick=async()=>{
  const T=Math.max(1,parseInt($("T").value)||1),md=mode(),algs=md==="both"?["iter","rec"]:[md];
  $("run").disabled=true;$("run").textContent="Menghitung...";
  try{
    const res={};
    for(const a of algs)res[a]=await proyeksi(a,T);
    const lbl={iter:"Iteratif",rec:"Rekursif (Strassen)"};
  $("runInfo").innerHTML=algs.map(a=>"<b>"+lbl[a]+"</b>: "+f(res[a].ms,3)+" ms, "+f(res[a].c)+" perkalian skalar").join(" &nbsp;|&nbsp; ")+" &nbsp;(T = "+T+" periode = "+(5*T)+" tahun"+(algs.includes("rec")?", ambang Strassen = "+thrVal("thr"):"")+")";
  tbl($("tRes"),["Wilayah","Populasi awal (jiwa)",...algs.map(a=>"Proyeksi "+lbl[a]+" (jiwa)"),"Perubahan"],
    names.map((n,i)=>[n,f(P0[i]),...algs.map(a=>f(res[a].out[i])),(res[algs[0]].out[i]-P0[i]>=0?"+":"")+f(res[algs[0]].out[i]-P0[i])]));
  }catch(e){alert("Gagal menghitung di server Go: "+e.message);}
  $("run").disabled=false;$("run").textContent="Hitung Proyeksi";};

// ===== Benchmark: dijalankan oleh Go =====
$("bench").onclick=async()=>{
  let sizes=$("sizes").value.split(",").map(s=>parseInt(s)).filter(x=>x>=1&&x<=2048);
  sizes=[...new Set(sizes)].sort((a,b)=>a-b);
  if(!sizes.length){alert("Isi minimal satu ukuran matriks (bilangan bulat 1 sampai 2048).");return;}
  $("bench").disabled=true;
  const thr=thrVal("thrB");thrUsed=thr;
  try{
    // satu permintaan per ukuran: hasil muncul bertahap dan browser tidak timeout pada n besar
    const hasil=[];
    for(const [i,n] of sizes.entries()){
      $("bench").textContent="Menghitung n = "+n+" ("+(i+1)+"/"+sizes.length+")...";
      hasil.push(...await api("/api/bench",{sizes:[n],threshold:thr}));
      series=hasil;render();}
  }
  catch(e){alert("Gagal menjalankan benchmark di server Go: "+e.message);}
  $("bench").disabled=false;$("bench").textContent="Jalankan Benchmark";};

function slope(pts){ // regresi log-log: kemiringan = eksponen
  const p=pts.filter(q=>q.n>=4&&q.v>0);if(p.length<2)return null;
  const x=p.map(q=>Math.log(q.n)),y=p.map(q=>Math.log(q.v)),mx=x.reduce((a,b)=>a+b)/x.length,my=y.reduce((a,b)=>a+b)/y.length;
  let nu=0,de=0;for(let i=0;i<x.length;i++){nu+=(x[i]-mx)*(y[i]-my);de+=(x[i]-mx)**2;}return nu/de;}

function render(){
  const md=mode();
  const head=["Input size (n × n)"],rows=series.map(s=>[f(s.n)]);
  if(md!=="rec"){head.push("Iteratif C(n)","Iteratif (ms)");series.forEach((s,i)=>rows[i].push(f(s.a.c),f(s.a.t,4)));}
  if(md!=="iter"){head.push("Strassen C(n)","Strassen (ms)");series.forEach((s,i)=>rows[i].push(f(s.b.c),f(s.b.t,4)));}
  if(md==="both"){head.push("Rasio waktu Strassen/Iteratif");series.forEach((s,i)=>rows[i].push(s.a.t>0?f(s.b.t/s.a.t,2)+"×":"-"));}
  tbl($("tBench"),head,rows);
  const leg=[];if(md!=="rec")leg.push('<span style="background:var(--a)"></span>Iteratif standar O(n³)');
  if(md!=="iter")leg.push('<span style="background:var(--b)"></span>Rekursif Strassen O(n^log₂7)');
  $("leg").innerHTML=leg.join("");
  draw();jelas();}

function fm2(v,m){return m==="c"?f(v)+" perkalian":f(v,v<1?4:2)+" ms";}
function jelas(){
  const md=mode(),m=$("metric").value,last=series[series.length-1];
  const lbl=m==="t"?"waktu rata-rata eksekusi (milidetik)":"jumlah perkalian skalar C(n), yaitu operasi dasar";
  let h="<b>Cara membaca grafik</b><ul>"+
   "<li><b>Sumbu X</b>: ukuran matriks n (matriks n × n), yaitu input size.</li>"+
   "<li><b>Sumbu Y</b>: "+lbl+". Makin tinggi berarti makin lama atau makin banyak operasi.</li>"+
   "<li><b>Garis biru</b> = iteratif (perkalian standar, tiga loop, O(n³)); <b>garis merah</b> = rekursif (Strassen, 7 pemanggilan rekursif, O(n<sup>log₂7</sup>) ≈ O(n<sup>2,81</sup>)). Ambang Strassen pada benchmark ini = "+thrUsed+(thrUsed===1?" (Strassen murni).":" (submatriks ≤ "+thrUsed+" dikerjakan cara standar).")+"</li>"+
   "<li><b>Kemiringan garis</b> menunjukkan kecepatan pertumbuhan: makin curam berarti makin cepat naik saat n membesar.</li>"+
   "<li>Pilihan di bagian 2 menentukan garis yang tampil: iteratif saja, rekursif saja, atau keduanya.</li></ul>";
  h+="<p style='margin:8px 0 0'><b>Hasil pengukuran Anda</b> (n = "+last.n+"): ";
  h+="iteratif "+f(last.a.c)+" perkalian ("+f(last.a.t,2)+" ms), Strassen "+f(last.b.c)+" perkalian ("+f(last.b.t,2)+" ms). ";
  h+="Strassen memakai "+f(last.a.c/last.b.c,2)+"× lebih sedikit perkalian";
  h+=last.b.t>last.a.t?", tetapi waktunya masih lebih lama karena overhead rekursi, alokasi submatriks, dan 18 penjumlahan matriks di tiap tingkat.":" dan juga lebih cepat dalam waktu.";
  h+="</p>";
  const va=last.a[m],vb=last.b[m];
  if(md==="both"&&Math.max(va,vb)/Math.max(Math.min(va,vb),1e-9)>10)
    h+="<p style='margin:6px 0 0'><b>Mengapa garis biru tampak datar?</b> Pada grafik ini, tinggi sumbu Y ditentukan oleh nilai terbesar (garis merah, "+fm2(Math.max(va,vb),m)+"). Garis biru sebenarnya tetap naik (dari "+fm2(series[0].a[m],m)+" ke "+fm2(va,m)+"), tetapi nilainya hanya "+f(Math.max(va,vb)/Math.min(va,vb),0)+"× lebih kecil sehingga tampak menempel di bawah. Pilih <b>Iteratif</b> saja di bagian 2 untuk melihat kenaikannya.</p>";
  const sa=slope(series.map(s=>({n:s.n,v:s.a[m]}))),sb=slope(series.map(s=>({n:s.n,v:s.b[m]})));
  if(sa!==null&&sb!==null){h+="<p style='margin:6px 0 0'><b>Perkiraan eksponen dari data</b> ("+(m==="t"?"waktu":"jumlah perkalian")+", regresi log-log): iteratif ≈ "+f(sa,2)+" (teori 3), Strassen ≈ "+f(sb,2)+" (teori 2,81"+(thrUsed>1?" untuk n jauh di atas ambang; pada n yang dekat dengan ambang kemiringan masih mendekati 3 karena sebagian besar pekerjaan memakai cara standar":"")+").</p>";}
  $("jelas").innerHTML=h;}

function draw(){
  const cv=$("cv"),dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
  cv.width=W*dpr;cv.height=H*dpr;const c=cv.getContext("2d");c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);
  const cs=getComputedStyle(document.documentElement),g=n=>cs.getPropertyValue(n).trim();
  const col={a:g("--a"),b:g("--b"),t:g("--mut"),g:g("--bd")};
  c.font="11px system-ui";c.fillStyle=col.t;
  if(!series){c.fillText("Klik 'Jalankan Benchmark' untuk menampilkan grafik.",16,30);$("jelas").innerHTML="Grafik membandingkan pertumbuhan waktu/operasi perkalian matriks iteratif (O(n³)) dan rekursif Strassen (O(n^log₂7)) terhadap ukuran matriks n. Jalankan benchmark untuk melihat penjelasannya.";return;}
  const md=mode(),m=$("metric").value,ks=[];
  if(md!=="rec")ks.push("a");if(md!=="iter")ks.push("b");
  const vals=ks.flatMap(k=>series.map(s=>s[k][m])).filter(v=>v>0);
  const L=62,R=14,T=12,B=40,pw=W-L-R,ph=H-T-B,maxN=series[series.length-1].n;
  const fm=v=>m==="c"?(v>=1e9?(v/1e9).toFixed(1)+" M":v>=1e6?(v/1e6).toFixed(1)+" jt":v>=1e3?(v/1e3).toFixed(v>=1e4?0:1)+" rb":v.toFixed(0)):(v>=100?v.toFixed(0):v>=1?v.toFixed(1):v.toPrecision(2));
  let X,Y,yt=[],xt=[];
  const maxY=Math.max(...vals)*1.08;
  X=n=>L+(n/maxN)*pw;Y=v=>T+ph-(v/maxY)*ph;
  for(let i=0;i<=4;i++)yt.push(maxY*i/4);
  for(let i=0;i<=4;i++)xt.push(Math.round(maxN*i/4));
  c.strokeStyle=col.g;c.lineWidth=1;c.textAlign="right";
  yt.forEach(v=>{const y=Y(v);c.beginPath();c.moveTo(L,y);c.lineTo(W-R,y);c.stroke();c.fillText(fm(v),L-6,y+4);});
  c.textAlign="center";xt.forEach(n=>{c.fillText(n,X(Math.max(n,1)),H-22);});
  c.fillText("Ukuran matriks n (n × n)",L+pw/2,H-6);
  c.save();c.translate(12,T+ph/2);c.rotate(-Math.PI/2);c.fillText(m==="t"?"Waktu (ms)":"Jumlah perkalian C(n)",0,0);c.restore();
  ks.forEach(k=>{
    c.strokeStyle=col[k];c.fillStyle=col[k];c.lineWidth=2;c.beginPath();
    series.forEach((s,i)=>{const x=X(s.n),y=Y(s[k][m]);i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();
    series.forEach(s=>{c.beginPath();c.arc(X(s.n),Y(s[k][m]),3,0,7);c.fill();});
    const lp=series[series.length-1],yy=Y(lp[k][m]),ot=ks.length>1?Y(lp[k==="a"?"b":"a"][m]):1e9,dy=(k==="a"&&Math.abs(ot-yy)<16)?14:-8;
    c.textAlign="right";c.fillText(fm(lp[k][m])+(m==="t"?" ms":""),X(lp.n)-6,yy+dy);});}

document.querySelectorAll('input[name=mode]').forEach(r=>r.onchange=()=>{if(series)render();$("runInfo").textContent="";$("tRes").innerHTML="";});
$("metric").onchange=()=>{draw();if(series)jelas();};
window.addEventListener("resize",draw);
buildInputs(FB);P0=POP.slice();B0=BASE.slice();
$("apply").onclick=applyData;applyData();draw();
</script>
</body>
</html>
`
