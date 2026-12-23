package com.poyo.al;

import java.io.*;
import java.util.*;
import java.util.concurrent.atomic.AtomicBoolean;

/** Karakter düzeyinde sinir ağı: gömme -> gizli katman (tanh) -> softmax. Adam ile eğitilir. */
public class Model {
    static final int CTX = 64, EMB = 16, HID = 192, IN = CTX * EMB, BATCH = 16;
    static final Locale TR = new Locale("tr", "TR");

    final String chars;                 // 0. karakter: boşluk doldurma
    private final int v;
    private final float[][] p, g, m, s; // ağırlık, gradyan, Adam
    private int step;
    private final Random rnd = new Random(42);
    private final float[] x = new float[IN], h = new float[HID], dx = new float[IN], dh = new float[HID], out;

    Model(String chars) {
        this.chars = chars;
        v = chars.length();
        out = new float[v];
        int[] size = {v * EMB, HID * IN, HID, v * HID, v};
        float[] scale = {0.5f, (float) Math.sqrt(6.0 / (IN + HID)), 0, (float) Math.sqrt(6.0 / (HID + v)), 0};
        p = new float[5][]; g = new float[5][]; m = new float[5][]; s = new float[5][];
        for (int k = 0; k < 5; k++) {
            p[k] = new float[size[k]]; g[k] = new float[size[k]];
            m[k] = new float[size[k]]; s[k] = new float[size[k]];
            for (int i = 0; i < size[k]; i++) p[k][i] = (rnd.nextFloat() * 2 - 1) * scale[k];
        }
    }

    static String clean(String t) {
        return t.replace("\uFEFF", "").replace("\r", "").toLowerCase(TR);
    }

    /** "soru|cevap" satırlarını ayıklar. */
    static List<String> pairs(String text) {
        List<String> list = new ArrayList<>();
        for (String line : clean(text).split("\n")) {
            int i = line.indexOf('|');
            if (i < 0) continue;
            String q = line.substring(0, i).trim(), a = line.substring(i + 1).trim();
            if (!q.isEmpty() && !a.isEmpty()) list.add(q + "|" + a + "\n");
        }
        return list;
    }

    static Model create(List<String> pairs) {
        Set<Character> set = new TreeSet<>();
        set.add('|'); set.add('\n');
        for (String t : pairs) for (char c : t.toCharArray()) set.add(c);
        StringBuilder b = new StringBuilder("\0");
        for (char c : set) if (c != 0) b.append(c);
        return new Model(b.toString());
    }

    int parameterCount() {
        int n = 0;
        for (float[] a : p) n += a.length;
        return n;
    }

    private static void push(int[] ctx, int id) {
        System.arraycopy(ctx, 1, ctx, 0, CTX - 1);
        ctx[CTX - 1] = id;
    }

    private void forward(int[] ctx) {
        float[] e = p[0], w1 = p[1], w2 = p[3];
        for (int i = 0; i < CTX; i++) System.arraycopy(e, ctx[i] * EMB, x, i * EMB, EMB);
        for (int j = 0; j < HID; j++) {
            float sum = p[2][j];
            int o = j * IN;
            for (int i = 0; i < IN; i++) sum += w1[o + i] * x[i];
            h[j] = (float) Math.tanh(sum);
        }
        float max = -Float.MAX_VALUE;
        for (int c = 0; c < v; c++) {
            float sum = p[4][c];
            int o = c * HID;
            for (int j = 0; j < HID; j++) sum += w2[o + j] * h[j];
            out[c] = sum;
            if (sum > max) max = sum;
        }
        float total = 0;
        for (int c = 0; c < v; c++) { out[c] = (float) Math.exp(out[c] - max); total += out[c]; }
        for (int c = 0; c < v; c++) out[c] /= total;
    }

    private float backward(int[] ctx, int target) {
        float loss = (float) -Math.log(out[target] + 1e-9f);
        float[] w1 = p[1], w2 = p[3];
        Arrays.fill(dh, 0); Arrays.fill(dx, 0);
        for (int c = 0; c < v; c++) {
            float d = out[c] - (c == target ? 1 : 0);
            g[4][c] += d;
            int o = c * HID;
            for (int j = 0; j < HID; j++) { g[3][o + j] += d * h[j]; dh[j] += d * w2[o + j]; }
        }
        for (int j = 0; j < HID; j++) {
            float d = dh[j] * (1 - h[j] * h[j]);
            g[2][j] += d;
            int o = j * IN;
            for (int i = 0; i < IN; i++) { g[1][o + i] += d * x[i]; dx[i] += d * w1[o + i]; }
        }
        for (int i = 0; i < CTX; i++)
            for (int k = 0; k < EMB; k++) g[0][ctx[i] * EMB + k] += dx[i * EMB + k];
        return loss;
    }

    private void adam(int n) {
        step++;
        float rate = (float) (0.002 * Math.sqrt(1 - Math.pow(0.999, step)) / (1 - Math.pow(0.9, step)));
        for (int k = 0; k < 5; k++)
            for (int i = 0; i < p[k].length; i++) {
                float d = g[k][i] / n;
                m[k][i] = 0.9f * m[k][i] + 0.1f * d;
                s[k][i] = 0.999f * s[k][i] + 0.001f * d * d;
                p[k][i] -= rate * m[k][i] / ((float) Math.sqrt(s[k][i]) + 1e-8f);
                g[k][i] = 0;
            }
    }

    /** Bir tur eğitim. Ortalama kaybı döndürür; durdurulursa -1. */
    float epoch(List<String> pairs, AtomicBoolean stop) {
        List<int[]> samples = new ArrayList<>(); // {çift, konum}
        for (int n = 0; n < pairs.size(); n++) {
            String t = pairs.get(n);
            for (int i = t.indexOf('|') + 1; i < t.length(); i++) samples.add(new int[]{n, i});
        }
        Collections.shuffle(samples, rnd);
        int[] ctx = new int[CTX];
        double total = 0;
        int inBatch = 0;
        for (int[] sm : samples) {
            if (stop.get()) return -1;
            String t = pairs.get(sm[0]);
            for (int i = 0; i < CTX; i++) {
                int at = sm[1] - CTX + i;
                ctx[i] = at < 0 ? 0 : Math.max(0, chars.indexOf(t.charAt(at)));
            }
            forward(ctx);
            total += backward(ctx, Math.max(0, chars.indexOf(t.charAt(sm[1]))));
            if (++inBatch == BATCH) { adam(inBatch); inBatch = 0; }
        }
        if (inBatch > 0) adam(inBatch);
        return (float) (total / Math.max(1, samples.size()));
    }

    String reply(String question) {
        int[] ctx = new int[CTX];
        for (char c : (clean(question).replace("|", "").replace("\n", " ").trim() + "|").toCharArray()) {
            int id = chars.indexOf(c);
            if (id > 0) push(ctx, id);
        }
        StringBuilder b = new StringBuilder();
        for (int n = 0; n < 200; n++) {
            forward(ctx);
            int best = 1;
            for (int c = 2; c < v; c++) if (out[c] > out[best]) best = c;
            if (chars.charAt(best) == '\n') break;
            b.append(chars.charAt(best));
            push(ctx, best);
        }
        return b.toString();
    }

    void save(File file) throws IOException {
        File tmp = new File(file.getPath() + ".tmp");
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
            o.writeUTF(chars);
            for (float[] a : p) for (float f : a) o.writeFloat(f);
        }
        if (!tmp.renameTo(file)) throw new IOException("Model kaydedilemedi");
    }

    static Model load(File file) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            Model model = new Model(in.readUTF());
            for (float[] a : model.p) for (int i = 0; i < a.length; i++) a[i] = in.readFloat();
            return model;
        }
    }
}
