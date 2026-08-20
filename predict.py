import os
import re
import urllib.parse
import joblib
import pandas as pd
import streamlit as st

def is_whitelisted(domain):
    if not domain:
        return False
    domain = domain.lower().strip()
    if domain.startswith('www.'):
        domain = domain[4:]
        
    trusted_domains = {
        'bbc.com', 'bbc.co.uk', 'google.com', 'google.co.in', 'apple.com', 
        'microsoft.com', 'amazon.com', 'netflix.com', 'github.com', 
        'wikipedia.org', 'yahoo.com', 'facebook.com', 'youtube.com', 
        'twitter.com', 'linkedin.com', 'instagram.com', 'reddit.com',
        'google.co.uk', 'nytimes.com', 'cnn.com', 'reuters.com', 'bloomberg.com'
    }
    
    if domain in trusted_domains:
        return True
    if domain.endswith('.gov') or domain.endswith('.edu'):
        return True
    for t_dom in trusted_domains:
        if domain.endswith('.' + t_dom):
            return True
    return False

def get_edit_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2+1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]

def detect_typosquatting(domain):
    if not domain:
        return None, None
    domain = domain.lower().strip()
    if domain.startswith('www.'):
        domain = domain[4:]
        
    parts = domain.split('.')
    if len(parts) >= 2:
        core = parts[-2]
    else:
        core = domain
        
    brands = ['google', 'microsoft', 'apple', 'amazon', 'netflix', 'bbc', 'facebook', 'yahoo', 'paypal', 'github', 'linkedin', 'twitter', 'instagram', 'reddit']
    
    # 1. Check for substring replica
    for brand in brands:
        if brand in domain and not is_whitelisted(domain):
            if brand == 'bbc':
                subparts = re.split(r'[-.]', domain)
                if 'bbc' in subparts:
                    return 'substring', brand
            else:
                return 'substring', brand
                
    # 2. Check for edit-distance typos
    subparts = core.split('-')
    for part in subparts:
        if len(part) < 3:
            continue
        for brand in brands:
            if part == brand:
                continue
            dist = get_edit_distance(part, brand)
            if len(brand) <= 4:
                continue
            if 5 <= len(brand) <= 6 and dist == 1:
                return 'typo', brand
            if len(brand) >= 7 and dist <= 2:
                return 'typo', brand
                
    return None, None

def extract_features(url):
    # Normalize URL if needed
    cleaned_url = url.strip()
    if not (cleaned_url.startswith('http://') or cleaned_url.startswith('https://')):
        # Prepend http:// to make it parseable
        temp_parsed = urllib.parse.urlparse('http://' + cleaned_url)
        if temp_parsed.netloc and '.' in temp_parsed.netloc:
            cleaned_url = 'http://' + cleaned_url
        else:
            cleaned_url = 'http://' + cleaned_url

    parsed = urllib.parse.urlparse(cleaned_url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc
    path = parsed.path
    
    # 1. url_length
    url_length = len(cleaned_url)
    
    # 2. valid_url
    is_ip = False
    ipv4_pattern = r'^(?:\d{1,3}\.){3}\d{1,3}$'
    domain = netloc.split(':')[0] if netloc else ""
    if domain:
        if re.match(ipv4_pattern, domain) or (domain.startswith('[') and domain.endswith(']')):
            is_ip = True
        valid_url = 1 if (scheme in ['http', 'https'] and ('.' in domain or is_ip)) else 0
    else:
        valid_url = 0
        
    # 3. at_symbol
    at_symbol = cleaned_url.count('@')
    
    # 4. sensitive_words_count
    sensitive_words = ['login', 'signin', 'bank', 'secure', 'verify', 'account', 'update', 'submit', 'admin', 'wp-admin', 'webmail', 'ebayisapi', 'paypal']
    sensitive_words_count = sum(cleaned_url.lower().count(word) for word in sensitive_words)
    
    # 5. path_length
    path_length = len(path)
    
    # 6. isHttps
    isHttps = 1 if scheme == 'https' else 0
    
    # 7. nb_dots
    nb_dots = cleaned_url.count('.')
    
    # 8. nb_hyphens
    nb_hyphens = cleaned_url.count('-')
    
    # 9. nb_and
    nb_and = cleaned_url.count('&')
    
    # 10. nb_or
    nb_or = cleaned_url.count('|') + cleaned_url.lower().count('or')
    
    # 11. nb_www
    nb_www = cleaned_url.lower().count('www')
    
    # 12. nb_com
    nb_com = cleaned_url.lower().count('com')
    
    # 13. nb_underscore
    nb_underscore = cleaned_url.count('_')
    
    # Additional requested features for reporting (directory slashes count)
    nb_slashes = cleaned_url.count('/')
    
    features_dict = {
        'url_length': url_length,
        'valid_url': valid_url,
        'at_symbol': at_symbol,
        'sensitive_words_count': sensitive_words_count,
        'path_length': path_length,
        'isHttps': isHttps,
        'nb_dots': nb_dots,
        'nb_hyphens': nb_hyphens,
        'nb_and': nb_and,
        'nb_or': nb_or,
        'nb_www': nb_www,
        'nb_com': nb_com,
        'nb_underscore': nb_underscore
    }
    
    return features_dict, is_ip, nb_slashes

def print_feature_importance(clf, features):
    importances = clf.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("\n" + "="*45)
    print("      FEATURE IMPORTANCE SCORES      ")
    print("="*45)
    print(f"| {'Feature Name':<25} | {'Importance':<13} |")
    print("-" * 45)
    for _, row in importance_df.iterrows():
        print(f"| {row['Feature']:<25} | {row['Importance']:<13.6f} |")
    print("="*45 + "\n")

def print_current_url_features(url, feats):
    print("\n" + "="*60)
    print(f"  EXTRACTED FEATURES FOR: {url}")
    print("="*60)
    print(f"| {'Feature Name':<25} | {'Value':<28} |")
    print("-" * 60)
    for feat_name, feat_val in feats.items():
        print(f"| {feat_name:<25} | {str(feat_val):<28} |")
    print("="*60 + "\n")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_file = os.path.join(base_dir, 'phishing_model.joblib')
    if not os.path.exists(model_file):
        model_file = 'phishing_model.joblib'
        
    if not os.path.exists(model_file):
        st.error(f"Error: Trained model 'phishing_model.joblib' not found. Please run 'train.py' first.")
        print(f"Error: Trained model 'phishing_model.joblib' not found.")
        return
        
    # Load model and metadata
    data = joblib.load(model_file)
    clf = data['model']
    features = data['features']
    safe_baselines = data['safe_baselines']
    
    # Print the Feature Importance table in terminal logs (runs once per load)
    if 'importance_printed' not in st.session_state:
        print_feature_importance(clf, features)
        st.session_state['importance_printed'] = True
    
    # --- Streamlit Web UI Layout ---
    st.set_page_config(page_title="AI Phishing URL Detector", layout="wide")
    st.title("🛡️Phishing URL Detector Model ")
    st.markdown("Inspect URL safety using lightweight text features and hybrid Machine Learning decision logic.")
    
    # Layout division: Left Column for predictions, Right Column for Feature Importance
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Interactive URL Predictor")
        url_input = st.text_input("Enter a URL to test:", value="https://example.com").strip()
        
        if url_input:
            # Extract features
            feats, is_ip, nb_slashes = extract_features(url_input)
            
            # Print the current URL features to terminal console if it changed
            if 'last_printed_url' not in st.session_state or st.session_state['last_printed_url'] != url_input:
                print_current_url_features(url_input, feats)
                st.session_state['last_printed_url'] = url_input
            
            # Parse domain for whitelist check
            normalized_url = url_input.strip()
            if not (normalized_url.startswith('http://') or normalized_url.startswith('https://')):
                normalized_url = 'http://' + normalized_url
            parsed_url = urllib.parse.urlparse(normalized_url)
            domain = parsed_url.netloc.split(':')[0] if parsed_url.netloc else ""
            
            # Check whitelist
            whitelisted = is_whitelisted(domain)
            
            # Check typosquatting
            typo_type, typo_brand = detect_typosquatting(domain)
            
            # Convert to DataFrame matching feature order
            test_df = pd.DataFrame([feats])[features]
            
            # Predict
            pred_class = clf.predict(test_df)[0]
            pred_prob = clf.predict_proba(test_df)[0]
            
            # Determine significant risk flags
            flags = []
            notices = []
            
            # Check HTTP Rule
            is_http_forced = url_input.strip().lower().startswith('http://')
            if is_http_forced:
                flags.append("CRITICAL ALERT: Connection uses unencrypted HTTP.")
            
            # 1. IP Address
            if is_ip:
                flags.append(f"CRITICAL: The domain uses a raw IP address instead of a hostname.")
            
            # 2. Directory slashes count
            if nb_slashes > 4:
                flags.append(f"SUSPICIOUS: Excessive count of directory slashes ({nb_slashes}). Safe average is typically <= 3.")
            
            # 3. Dots count
            if feats['nb_dots'] > max(3.0, safe_baselines.get('nb_dots', 2.0) + 1):
                flags.append(f"SUSPICIOUS: High number of dots ({feats['nb_dots']}). Safe average: {safe_baselines.get('nb_dots', 0.0):.2f}.")
                
            # 4. Hyphens count
            if feats['nb_hyphens'] > max(2.0, safe_baselines.get('nb_hyphens', 0.0) + 1):
                flags.append(f"SUSPICIOUS: High number of hyphens ({feats['nb_hyphens']}). Safe average: {safe_baselines.get('nb_hyphens', 0.0):.2f}.")
                
            # 5. Sensitive words
            if feats['sensitive_words_count'] > 0:
                flags.append(f"SUSPICIOUS: Contains {feats['sensitive_words_count']} phishing-sensitive word(s) (e.g. login, verify, secure).")
                
            # 6. URL length
            if feats['url_length'] > max(75, safe_baselines.get('url_length', 50) + 20):
                flags.append(f"SUSPICIOUS: URL is abnormally long ({feats['url_length']} chars). Safe average: {safe_baselines.get('url_length', 0.0):.2f}.")
                
            # 7. Path length
            if feats['path_length'] > max(50, safe_baselines.get('path_length', 25) + 20):
                flags.append(f"SUSPICIOUS: URL path is abnormally long ({feats['path_length']} chars). Safe average: {safe_baselines.get('path_length', 0.0):.2f}.")
                
            # 8. HTTPS Notice
            if feats['isHttps'] == 0 and not is_http_forced:
                notices.append(f"NOTICE: Connection is HTTP (not HTTPS).")
                
            # 9. At symbol
            if feats['at_symbol'] > 0:
                flags.append(f"WARNING: Contains '@' symbol, which can be used to obfuscate credentials.")
                
            # 10. Underscores
            if feats['nb_underscore'] > max(1.0, safe_baselines.get('nb_underscore', 0.0) + 1):
                flags.append(f"SUSPICIOUS: High number of underscores ({feats['nb_underscore']}). Safe average: {safe_baselines.get('nb_underscore', 0.0):.2f}.")

            # Apply hybrid override and whitelist logic
            overridden = False
            override_reason = ""
            
            # 1. Force HTTP Rule overrides everything to MALICIOUS
            if is_http_forced:
                pred_class = 1
                overridden = True
                override_reason = "Forced MALICIOUS due to plain HTTP connection"
                # Keep only HTTP critical flag
                flags = ["CRITICAL ALERT: Connection uses unencrypted HTTP."]
                notices = []
            # 2. Force IP Address Rule overrides everything to MALICIOUS
            elif is_ip:
                pred_class = 1
                overridden = True
                override_reason = "Forced MALICIOUS due to domain containing a raw IP address"
                # Keep only IP critical flag
                flags = ["CRITICAL ALERT: The domain uses a raw IP address instead of a hostname."]
                notices = []
            # 3. Force Typosquatting Rule overrides everything to MALICIOUS
            elif typo_type is not None:
                pred_class = 1
                overridden = True
                override_reason = f"Forced MALICIOUS due to brand impersonation of '{typo_brand.capitalize()}'"
                # Set specific typosquatting explanation
                if typo_type == 'substring':
                    flags = [f"CRITICAL ALERT: URL contains the brand name '{typo_brand.capitalize()}' but is not registered to the official organization. This is a trademark impersonation threat."]
                else:
                    flags = [f"CRITICAL ALERT: Domain uses a replica/typo of the trusted brand name '{typo_brand.capitalize()}'. This is a typosquatting impersonation threat."]
                
                # Keep sensitive word flag if any
                if feats['sensitive_words_count'] > 0:
                    flags.append(f"SUSPICIOUS: Contains {feats['sensitive_words_count']} phishing-sensitive word(s) (e.g. login, verify, secure).")
                notices = []
            else:
                # check if URL is structurally normal:
                # URL length < 25, dot count <= 3, hyphen count == 0, and sensitive words == 0
                is_normal = (
                    feats['url_length'] < 25 and
                    feats['nb_dots'] <= 3 and
                    feats['nb_hyphens'] == 0 and
                    feats['sensitive_words_count'] == 0 and
                    not is_ip and
                    feats['at_symbol'] == 0
                )
                
                # Check whitelist first (under HTTPS)
                if whitelisted:
                    pred_class = 0
                    overridden = True
                    override_reason = "Domain is in the trusted whitelist"
                # Check if it has completely normal features under HTTPS (even if model predicts MALICIOUS)
                elif pred_class == 1 and is_normal:
                    pred_class = 0
                    overridden = True
                    override_reason = "Overridden to SAFE (all structural features are completely normal)"

            status = "MALICIOUS" if pred_class == 1 else "SAFE"
            
            if overridden:
                prob = 100.00
            else:
                prob = pred_prob[pred_class] * 100
                
            # Result visual box display
            if status == "MALICIOUS":
                st.error(f"🔴 **RESULT: {status} (Confidence: {prob:.2f}%)**")
                if overridden:
                    st.info(f"💡 **Override Rule Applied**: {override_reason}")
            else:
                st.success(f"🟢 **RESULT: {status} (Confidence: {prob:.2f}%)**")
                if overridden:
                    st.info(f"💡 **Override Rule Applied**: {override_reason}")
            
            # Diagnostic features table display
            st.markdown("### Diagnostic Feature Metrics")
            metrics_data = {
                "Feature Name": [
                    "URL Character Length", "Dots Count", "Hyphens Count", "Slashes Count", 
                    "IP Address Domain Check", "HTTPS Protocol Check", "Sensitive Words count"
                ],
                "Current Value": [
                    feats['url_length'], feats['nb_dots'], feats['nb_hyphens'], nb_slashes,
                    "Yes (IP Address)" if is_ip else "No (Hostname)", "Yes (HTTPS)" if feats['isHttps'] == 1 else "No (HTTP)",
                    feats['sensitive_words_count']
                ],
                "Benign Safe Avg (Baseline)": [
                    f"{safe_baselines.get('url_length', 0.0):.1f}", 
                    f"{safe_baselines.get('nb_dots', 0.0):.1f}", 
                    f"{safe_baselines.get('nb_hyphens', 0.0):.1f}", 
                    "N/A", "N/A", "N/A", "N/A"
                ]
            }
            st.table(pd.DataFrame(metrics_data).astype(str))
            
            # Explanations list display
            st.markdown("### Decision Explanations")
            
            if status == "MALICIOUS":
                if flags:
                    st.markdown("The URL was flagged as **MALICIOUS** due to the following structural risk factors:")
                    for flag in flags:
                        st.markdown(f"- 🚨 **{flag}**")
                else:
                    st.markdown("🤖 **AI PATTERN DETECTION**: The model flagged this URL based on structural text trends matching known malicious signatures.")
                
                if notices:
                    st.markdown("---")
                    st.markdown("#### Additional Notices:")
                    for notice in notices:
                        st.markdown(f"- ⚠️ *{notice}*")
            else:
                st.markdown("- ✅ **No significant risk flags triggered. URL structural parameters appear normal.**")
                if notices:
                    st.markdown("---")
                    st.markdown("#### Notices:")
                    for notice in notices:
                        st.markdown(f"- ⚠️ *{notice}*")
                        
    with col2:
        st.subheader("Current URL Features (Dynamic)")
        if url_input:
            # Extract features dynamically for the chart/table
            feats_dynamic, _, _ = extract_features(url_input)
            current_features_df = pd.DataFrame({
                'Feature': list(feats_dynamic.keys()),
                'Value': list(feats_dynamic.values())
            })
            
            # Render dynamic bar chart and table
            st.bar_chart(current_features_df.set_index('Feature'))
            st.table(current_features_df.astype(str))
        else:
            st.info("Enter a URL to see dynamic feature analysis.")
            
        with st.expander("Show AI Model Feature Importances (Static Reference)"):
            importances = clf.feature_importances_
            importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            st.bar_chart(importance_df.set_index('Feature'))
            st.table(importance_df.astype(str))

if __name__ == '__main__':
    main()
