from app.core.supabase_client import supabase
from app.services.rag_retriever import retrieve_brand_cta_patterns
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


brands = ["26 motor premium", "vuelo"]

for brand in brands:
    print(f"\n--- Testing CTA patterns for {brand} ---")
    patterns = retrieve_brand_cta_patterns(brand)
    if patterns:
        print(f"FOUND {len(patterns)} CTA patterns:")
        for i, p in enumerate(patterns, 1):
            print(f"  Pattern {i}: {p[:200]}")
    else:
        print("NOT FOUND via retrieve_brand_cta_patterns")
        print("\nChecking all chunks manually...")
        res = supabase.table("reference_chunks").select(
            "id, content").eq("brand", brand).execute()
        for row in res.data:
            content = row["content"]
            keywords = ["whatsapp", "hubungi", "konsultasi", "klik", "kunjungi", "booking",
                        "kontak", "butuh bantuan", "wa.me", "silakan hubungi", "chat kami"]
            found = [kw for kw in keywords if kw.lower() in content.lower()]
            if found:
                print(
                    f"Manual check found keywords {found} in chunk {row['id']}: {content[:100]}")
