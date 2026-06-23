"""
=============================================================
  DecodeLabs Industrial Training Kit — Batch 2026
  Project 1: Rule-Based AI Chatbot
  Intern: Bushra Khan | Sukkur IBA University
=============================================================
  Architecture: IPO Model (Input → Process → Output)
  Core Pattern: Dictionary O(1) lookup + Fallback
  Dataset: DecodeLabs E-Commerce Orders (1,200 records)
=============================================================
"""

RESPONSES = {

    "hello":        "Hello! Welcome to DecodeLabs Store Assistant 🤖  How can I help you today?",
    "hi":           "Hi there! I'm your DecodeLabs shopping assistant. Ask me anything!",
    "hey":          "Hey! Ready to help. What would you like to know?",
    "good morning": "Good morning! Hope you're having a great day. How can I assist you?",
    "good evening": "Good evening! What can I help you with tonight?",

    "products":
        "We carry 7 product categories:\n"
        "  📦 Laptop   | 📱 Phone   | 🖥 Monitor\n"
        "  📋 Tablet   | 🖨 Printer | 🪑 Chair | 🗃 Desk\n"
        "Type a product name for its details.",

    "laptop":
        "💻 Laptop — Avg order value: $1,110.56 | 173 orders placed.\n"
        "Our top-selling premium device. Highly recommended!",

    "phone":
        "📱 Phone — Avg order value: $972.58 | 156 orders placed.\n"
        "Budget-friendly and always in demand.",

    "monitor":
        "🖥 Monitor — Avg order value: $1,077.62 | 163 orders placed.\n"
        "Great for home offices and gaming setups.",

    "tablet":
        "📋 Tablet — Avg order value: $1,042.28 | 179 orders placed.\n"
        "One of our best-sellers — versatile and portable.",

    "printer":
        "🖨 Printer — Avg order value: $1,080.73 | 181 orders placed.\n"
        "Our #1 best-selling product category!",

    "chair":
        "🪑 Chair — Avg order value: $1,098.99 | 178 orders placed.\n"
        "Top ergonomic picks for long work sessions.",

    "desk":
        "🗃 Desk — Avg order value: $985.06 | 170 orders placed.\n"
        "Affordable and practical workspace solutions.",

    "orders":
        "📊 Order Summary (1,200 total orders):\n"
        "  ✅ Delivered : 231  |  🚚 Shipped : 235\n"
        "  ⏳ Pending   : 237  |  ❌ Cancelled: 250\n"
        "  🔄 Returned  : 247\n"
        "Average order value: $1,053.97",

    "total orders":
        "We have processed a total of 1,200 orders in our dataset.",

    "revenue":
        "💰 Total Revenue from all orders: $1,264,761.96\n"
        "Average order value: $1,053.97",

    "best seller":
        "🏆 Our best-selling product is the Printer with 181 orders,\n"
        "followed closely by Tablet (179) and Chair (178).",

    "payment":
        "💳 We accept 5 payment methods:\n"
        "  1. Online Banking (258 orders — most popular)\n"
        "  2. Cash           (246 orders)\n"
        "  3. Credit Card    (234 orders)\n"
        "  4. Debit Card     (232 orders)\n"
        "  5. Gift Card      (230 orders)",

    "payment methods":
        "💳 We accept 5 payment methods:\n"
        "  1. Online Banking (258 orders — most popular)\n"
        "  2. Cash           (246 orders)\n"
        "  3. Credit Card    (234 orders)\n"
        "  4. Debit Card     (232 orders)\n"
        "  5. Gift Card      (230 orders)",

    "coupon":
        "🏷 Active Coupon Codes:\n"
        "  • FREESHIP  — Free shipping on your order\n"
        "  • SAVE10    — 10%% off your total\n"
        "  • WINTER15  — 15%% off seasonal items\n"
        "FREESHIP is the most used code (313 orders)!",

    "discount":
        "🏷 Active Coupon Codes:\n"
        "  • FREESHIP  — Free shipping on your order\n"
        "  • SAVE10    — 10%% off your total\n"
        "  • WINTER15  — 15%% off seasonal items",

    "promo":
        "🏷 Current promo codes: FREESHIP, SAVE10, WINTER15\n"
        "Type 'coupon' for full details.",

    "referral":
        "📣 How customers find us:\n"
        "  📸 Instagram : 259  |  📧 Email    : 250\n"
        "  🔍 Google    : 241  |  👥 Facebook : 228\n"
        "  🤝 Referral  : 222\n"
        "Instagram is our top marketing channel!",

    "marketing":
        "📣 Our top customer acquisition channels:\n"
        "Instagram → Email → Google → Facebook → Referral",

    # ── Order Status Queries ───────────────────────────────
    "track order":
        "🔍 To track your order, use your Tracking Number (format: TRKxxxxxxxx).\n"
        "Each order in our system has a unique tracking ID assigned at shipment.",

    "cancelled":
        "❌ Cancellation Info:\n"
        "250 orders have been cancelled in our records.\n"
        "To cancel an order, contact support before it is shipped.",

    "returned":
        "🔄 Return Info:\n"
        "247 orders were returned.\n"
        "We offer hassle-free returns. Contact support with your Order ID.",

    "delivered":
        "✅ Delivery Info:\n"
        "231 orders successfully delivered.\n"
        "Expect delivery within 3-7 business days.",

    "shipping":
        "🚚 Shipping Info:\n"
        "235 orders are currently shipped/in-transit.\n"
        "Use code FREESHIP at checkout to waive shipping fees!",

    "help":
        "🆘 I can answer questions about:\n"
        "  products, orders, revenue, payment, coupon,\n"
        "  referral, shipping, track order, best seller\n"
        "Just type any of these keywords!",

    "about":
        "🤖 DecodeLabs Store Assistant\n"
        "Built by: Bushra Khan | Sukkur IBA University\n"
        "Project 1 — Rule-Based AI Chatbot | Batch 2026\n"
        "Knowledge base: 1,200 real e-commerce orders.",

    "who are you":
        "I am the DecodeLabs Store Assistant 🤖 — a rule-based AI chatbot\n"
        "trained on 1,200 e-commerce orders to answer your shopping queries!",

    "thank you":  "You're welcome! Feel free to ask anything else. 😊",
    "thanks":     "Happy to help! Is there anything else you need?",
}


def sanitize(raw_input: str) -> str:
    """Normalize raw user input: lowercase + strip whitespace."""
    return raw_input.lower().strip()



FALLBACK = (
    "🤔 I didn't quite understand that.\n"
    "Try keywords like: products, orders, payment, coupon,\n"
    "revenue, referral, shipping, help, or a product name."
)

EXIT_COMMANDS = {"exit", "quit", "bye", "goodbye", "q"}


def get_response(clean_input: str) -> str:
    """
    O(1) dictionary lookup with fallback.
    Also performs partial keyword matching for flexibility.
    """
    # Direct exact match — O(1)
    if clean_input in RESPONSES:
        return RESPONSES[clean_input]

    for keyword in RESPONSES:
        if keyword in clean_input:
            return RESPONSES[keyword]

    return FALLBACK

def run_chatbot():
    print("=" * 60)
    print("  🤖  DecodeLabs Store Assistant — Rule-Based Chatbot")
    print("  📦  Knowledge Base: 1,200 E-Commerce Orders")
    print("  Type 'help' to see what I can answer.")
    print("  Type 'exit' / 'quit' / 'bye' to end the session.")
    print("=" * 60)

    while True:
        raw_input = input("\nYou: ")
        clean_input = sanitize(raw_input)
        if not clean_input:
            print("Bot: Please type something! (Type 'help' for options)")
            continue
        if clean_input in EXIT_COMMANDS:
            print("\nBot: Goodbye! Thanks for shopping with DecodeLabs. 👋")
            print("     Session ended.\n")
            break
        response = get_response(clean_input)

        print(f"\nBot: {response}")

if __name__ == "__main__":
    run_chatbot()
