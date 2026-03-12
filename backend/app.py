from flask import Flask, request, jsonify, session
from groq import Groq
import os
from flask_cors import CORS
from dotenv import load_dotenv
from pathlib import Path
from amazon_paapi import AmazonApi
import re
from datetime import datetime, timedelta

# Load environment variables
load_dotenv(Path(__file__).parent / 'key.env')

app = Flask(__name__)
CORS(app)
app.secret_key = os.urandom(24)

# Initialize clients
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
amazon_api = AmazonApi(
    key=os.getenv("AMAZON_ACCESS_KEY"),
    secret=os.getenv("AMAZON_SECRET_KEY"),
    tag=os.getenv("AMAZON_ASSOCIATE_TAG"),
    country="US"  
)

# Simple cache for Amazon product results
product_cache = {}
CACHE_DURATION = timedelta(hours=1)

SYSTEM_MESSAGE = """You are a specialized PC building assistant. When recommending specific products, always format them with double brackets, like this: [[Product Name]]. Limit your recommendations to 3-4 key components maximum to avoid overwhelming the system. For example:

Recommended Core Components:
• CPU: [[AMD Ryzen 7 5800X]]
• GPU: [[NVIDIA RTX 3070]]
• RAM: [[Corsair Vengeance LPX 32GB DDR4]]"""

def get_cached_product(product_name):
    """Get product from cache if it exists and is not expired"""
    if product_name in product_cache:
        cache_entry = product_cache[product_name]
        if datetime.now() - cache_entry['timestamp'] < CACHE_DURATION:
            return cache_entry['data']
    return None

def cache_product(product_name, data):
    """Cache product data with timestamp"""
    product_cache[product_name] = {
        'data': data,
        'timestamp': datetime.now()
    }

def clean_amazon_url(url):
    """Clean Amazon URL to remove tracking parameters and add affiliate tag"""
    # Extract ASIN if present
    asin_match = re.search(r'/dp/([A-Z0-9]{10})', url)
    if asin_match:
        asin = asin_match.group(1)
        return f"https://www.amazon.com/dp/{asin}?tag={os.getenv('AMAZON_ASSOCIATE_TAG')}"
    
    # If no ASIN found, create a clean search URL
    product_name = re.search(r'k=([^&]+)', url)
    if product_name:
        return f"https://www.amazon.com/s?k={product_name.group(1)}&tag={os.getenv('AMAZON_ASSOCIATE_TAG')}"
    
    return url

def search_amazon(product_name):
    """
    Search Amazon without delays
    """
    # Check cache first
    cached_result = get_cached_product(product_name)
    if cached_result:
        return cached_result

    try:
        response = amazon_api.search_items(
            keywords=product_name,
            search_index='Electronics',
            item_count=1
        )
        
        if response and 'Items' in response and response['Items']:
            item = response['Items'][0]
            original_url = item.get('DetailPageURL', '')
            clean_url = clean_amazon_url(original_url)
            
            result = {
                'name': product_name,
                'url': clean_url,
                'price': item.get('Offers', {}).get('Listings', [{}])[0].get('Price', {}).get('DisplayAmount', 'Check price on Amazon')
            }
            cache_product(product_name, result)
            return result
            
    except Exception as e:
        print(f"Error searching for {product_name}: {e}")
    
    # Fallback: Create a clean search URL
    encoded_name = product_name.replace(' ', '+')
    result = {
        'name': product_name,
        'url': f"https://www.amazon.com/s?k={encoded_name}&tag={os.getenv('AMAZON_ASSOCIATE_TAG')}",
        'price': 'Check price on Amazon'
    }
    cache_product(product_name, result)
    return result

def process_response_with_affiliate_links(assistant_response):
    """
    Process the assistant's response and add affiliate links
    """
    products = list(set(re.findall(r'\[\[(.*?)\]\]', assistant_response)))
    
    if not products:
        return assistant_response, []
    
    affiliate_links = []
    modified_response = assistant_response
    
    for product in products:
        result = search_amazon(product)
        if result:
            affiliate_link = f"• {result['name']}: {result['price']} - [View on Amazon]({result['url']})"
            affiliate_links.append(affiliate_link)
            
            modified_response = modified_response.replace(
                f"[[{product}]]",
                f"{product} ({result['price']})"
            )
    
    if affiliate_links:
        modified_response += "\n\nProduct Links:\n" + "\n".join(affiliate_links)
    
    return modified_response, affiliate_links

@app.route('/api/ask', methods=['POST'])
def ask_assistant():
    """Endpoint to process PC-related questions and return response with affiliate links"""
    data = request.json
    user_input = data.get("question", "")
    
    if not user_input:
        return jsonify({"error": "No question provided."}), 400

    if 'conversation' not in session:
        session['conversation'] = []
    
    try:
        messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
        messages.extend(session['conversation'][-5:])
        messages.append({"role": "user", "content": user_input})

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=2048,
            top_p=1,
            stream=False
        )

        initial_reply = completion.choices[0].message.content
        processed_reply, affiliate_links = process_response_with_affiliate_links(initial_reply)

        session['conversation'].append({"role": "user", "content": user_input})
        session['conversation'].append({"role": "assistant", "content": processed_reply})

        return jsonify({
            "reply": processed_reply,
            "affiliate_links": affiliate_links
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)