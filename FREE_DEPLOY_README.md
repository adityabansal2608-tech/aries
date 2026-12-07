# VayuCommand R5 / AERIS Dwarka — 100% FREE live (Render free + Supabase free)

Free host ki disk ephemeral hoti hai, isliye is build me **auto backup/restore** hai: SQLite DB (users, complaints, tasks, audit) aur complaint photos Supabase ke private table me save hote hain, aur har cold start pe wapas aate hain.

## GitHub pe upload (zip se, free - Codespaces)
GitHub web zip extract nahi karta. Free tareeka:
1. GitHub pe naya **private** repo banao (khaali).
2. Repo page > green **Code** button > **Codespaces** > *Create codespace on main* (free quota milta hai).
3. Khule editor me left Explorer me **zip file drag-drop** karo.
4. Terminal (neeche) me:
   ```
   unzip *.zip && cp -r VayuCommand_R5_Dwarka_AERIS_Free_Slim/. . && rm -rf VayuCommand_R5_Dwarka_AERIS_Free_Slim *.zip
   git add -A && git commit -m "deploy" && git push
   ```
5. Codespace band kar do. Ab Render me ye repo chuno.
(Is Slim build me ~80 files / ~30 MB hain; models gzip hain, isliye web upload bhi (100 file limit) chal sakta hai.)

## One-time setup (sab free)
1. **Supabase SQL Editor** me chalao (agar pehle nahi chalaye): `supabase/migrations/20261207_aeris_sync.sql` aur **`supabase/migrations/20261207_backup_chunks.sql`** (naya, backup table; public key se band hai).
2. **GitHub**: is folder ko repo me push karo (`.env` push mat karo).
3. **Render** > New > **Blueprint** > repo chuno. `render.yaml` free plan pe service bana dega.
4. Render Environment me `FREE_ENV_PASTE_PRIVATE.env` ka content paste karo (Bulk edit). `SUPABASE_URL` aur `SUPABASE_SECRET_KEY` backup ke liye **zaroori** hain.
5. Deploy ke baad logs me `Backup restore: no_backup_yet` (pehli baar) ya `restored` dikhna chahiye.
6. **Sone se bachane ke liye**: uptimerobot.com (free) pe HTTP monitor banao, URL `https://<service>.onrender.com/health`, interval 5 min. Render free 750 hrs/month deta hai = ek service 24x7 ke liye kaafi. Ping na ho to 15 min idle ke baad service so jaati hai (wapas uthne me ~1 min lagta hai).
7. Admin login ke baad backup status: `GET /api/admin/backup`; turant backup: `POST /api/admin/backup/run`.

## Kaise kaam karta hai
- Startup pe DB Supabase se restore hoti hai (init_db se pehle). Chalte waqt har 2 min me (agar DB badli ho) snapshot upload hota hai, aur shutdown pe aakhri baar.
- Agar restore **error** de (jaise table nahi bana / Supabase down), us run me upload band rehta hai, taaki khaali DB purane backup ko overwrite na kar de.
- Max data-loss window: ~2 min (agar service achanak crash ho). Normal sleep/redeploy pe shutdown flush chalta hai.
- Free-tier limits ke hisaab se off: AAI auto-learning/retraining (packaged trained models chalte hain), local vision (SigLIP), eager demo-forecast training (lazy hai). OpenAQ live refresh chalta rehta hai jab tak service jagi hai.

## Risk (seedhi baat)
- Render free me sirf **512 MB RAM** hai. Local measure: libraries + demo model ~210 MB, FastAPI/requests ke saath ~350-450 MB estimate. Chal sakta hai, par out-of-memory ka risk hai. Logs me "Out of memory" aaye to isi Docker package ko **Oracle Cloud Always Free VM** (24 GB RAM, persistent disk) par chalao, ya `render.paid-disk.yaml` use karo.
- Demo accounts startup pe `VAYU_DEMO_PASSWORD` se seed hote hain. Strong password rakho; pehle login ke baad asli staff accounts banao, demo accounts band karo.
- Jo keys chat/zip me share hui, unhe rotate karo.
- Backup table me password hashes aur complaint data hai: RLS on hai, sirf server secret key access kar sakti hai. `SUPABASE_SECRET_KEY` kabhi frontend/GitHub me mat daalo.
