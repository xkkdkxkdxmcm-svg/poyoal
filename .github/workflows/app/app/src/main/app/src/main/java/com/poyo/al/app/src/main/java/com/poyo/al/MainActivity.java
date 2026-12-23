package com.poyo.al;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    private static final int PICK = 1, MAX_BYTES = 200_000;
    private final AtomicBoolean stop = new AtomicBoolean();
    private boolean training;
    private Model model;
    private List<String> pairs;
    private Button load, train, reset, send;
    private TextView status, chat;
    private EditText input;
    private ScrollView scroll;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (12 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        LinearLayout bar = new LinearLayout(this);
        load = button(bar, "Veri yükle", v -> pick());
        train = button(bar, "Eğit", v -> toggle());
        reset = button(bar, "Sıfırla", v -> confirmReset());
        root.addView(bar);

        status = new TextView(this);
        root.addView(status);
        chat = new TextView(this);
        chat.setTextSize(17);
        chat.setTextIsSelectable(true);
        scroll = new ScrollView(this);
        scroll.addView(chat);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1));

        LinearLayout row = new LinearLayout(this);
        row.setGravity(Gravity.CENTER_VERTICAL);
        input = new EditText(this);
        input.setHint("Mesaj yaz");
        row.addView(input, new LinearLayout.LayoutParams(0, -2, 1));
        send = new Button(this);
        send.setText("Gönder");
        send.setOnClickListener(v -> send());
        row.addView(send);
        root.addView(row);
        setContentView(root);

        restore();
        refresh();
    }

    private Button button(LinearLayout bar, String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(l);
        bar.addView(b, new LinearLayout.LayoutParams(0, -2, 1));
        return b;
    }

    private File dataFile() { return new File(getFilesDir(), "veri.txt"); }
    private File modelFile() { return new File(getFilesDir(), "model.bin"); }

    private void restore() {
        try {
            if (dataFile().exists()) {
                try (InputStream in = new FileInputStream(dataFile())) {
                    pairs = Model.pairs(read(in));
                }
                model = modelFile().exists() ? Model.load(modelFile()) : Model.create(pairs);
            }
        } catch (IOException e) {
            toast("Kayıt okunamadı, veriyi tekrar yükle");
            model = null;
            pairs = null;
        }
    }

    private void refresh() {
        load.setEnabled(!training);
        reset.setEnabled(!training && model != null);
        send.setEnabled(!training && model != null);
        train.setEnabled(model != null);
        train.setText(training ? "Durdur" : "Eğit");
        if (!training)
            status.setText(model == null ? "Önce bir .txt veri dosyası yükle (her satır: soru|cevap)"
                    : pairs.size() + " soru-cevap, " + model.parameterCount() + " parametre. Hazır.");
    }

    private void pick() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("text/*");
        startActivityForResult(i, PICK);
    }

    private static String read(InputStream in) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = in.read(buf)) > 0) {
            out.write(buf, 0, n);
            if (out.size() > MAX_BYTES) throw new IOException("Dosya çok büyük (en fazla 200 KB)");
        }
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != PICK || result != RESULT_OK || data == null || data.getData() == null) return;
        try (InputStream in = getContentResolver().openInputStream(data.getData())) {
            String text = read(in);
            List<String> list = Model.pairs(text);
            if (list.isEmpty()) {
                toast("soru|cevap biçiminde satır bulunamadı");
                return;
            }
            try (OutputStream out = new FileOutputStream(dataFile())) {
                out.write(text.getBytes(StandardCharsets.UTF_8));
            }
            modelFile().delete();
            pairs = list;
            model = Model.create(list);
            chat.setText("");
            refresh();
        } catch (IOException e) {
            toast(e.getMessage());
        }
    }

    private void toggle() {
        if (training) {
            stop.set(true);
            train.setEnabled(false);
            return;
        }
        training = true;
        stop.set(false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        refresh();
        status.setText("Eğitim başladı...");
        final Model m = model;
        final List<String> data = pairs;
        new Thread(() -> {
            String end = "Eğitim durduruldu";
            try {
                for (int n = 1; !stop.get(); n++) {
                    float loss = m.epoch(data, stop);
                    if (loss < 0) break;
                    String msg = "Tur " + n + ", kayıp: " + String.format("%.4f", loss);
                    runOnUiThread(() -> status.setText(msg));
                    if (n % 5 == 0) m.save(modelFile());
                    if (loss < 0.02f) { end = "Eğitim tamamlandı"; break; }
                }
                m.save(modelFile());
            } catch (Exception e) {
                end = "Hata: " + e.getMessage();
            }
            final String last = end;
            runOnUiThread(() -> {
                training = false;
                getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
                refresh();
                toast(last);
            });
        }).start();
    }

    private void send() {
        String q = input.getText().toString().trim();
        if (q.isEmpty() || model == null || training) return;
        chat.append("Sen: " + q + "\nYapay zeka: " + model.reply(q) + "\n\n");
        input.setText("");
        scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
    }

    private void confirmReset() {
        new AlertDialog.Builder(this)
                .setMessage("Modelin öğrendikleri silinsin mi?")
                .setPositiveButton("Sil", (d, w) -> {
                    modelFile().delete();
                    model = Model.create(pairs);
                    chat.setText("");
                    refresh();
                })
                .setNegativeButton("Vazgeç", null)
                .show();
    }

    private void toast(String s) {
        Toast.makeText(this, s, Toast.LENGTH_LONG).show();
    }

    @Override
    protected void onDestroy() {
        stop.set(true);
        super.onDestroy();
    }
}
