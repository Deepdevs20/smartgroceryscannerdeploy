// ============================================
// Smart Grocery Scanner — Backend Server
// ============================================
// This server handles:
// 1. Barcode lookup via Open Food Facts API
// 2. Image analysis via Gemini Vision API
// 3. AI health analysis via Gemini Pro
// ============================================

const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');

// Load environment variables from .env file
require('dotenv').config();

// Google Generative AI SDK
const { GoogleGenerativeAI } = require('@google/generative-ai');

// ============================================
// Configuration
// ============================================
const app = express();
const PORT = process.env.PORT || 3000;

// Initialize Gemini AI with your API key
// INSERT GEMINI API KEY in the .env file
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// Multer setup for image uploads (stored in memory as buffer)
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB max
  fileFilter: (req, file, cb) => {
    // Only allow image files
    const allowed = ['image/jpeg', 'image/png', 'image/webp', 'image/heic'];
    if (allowed.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error('Only JPEG, PNG, WebP, and HEIC images are allowed'));
    }
  },
});

// ============================================
// Middleware
// ============================================
app.use(cors());
app.use(express.json({ limit: '15mb' }));
app.use(express.urlencoded({ extended: true }));

// Serve frontend static files
app.use(express.static(path.join(__dirname, '..', 'frontend')));

// ============================================
// Helper: Fetch product from Open Food Facts
// ============================================
async function fetchOpenFoodFacts(barcode) {
  try {
    const url = `https://world.openfoodfacts.org/api/v2/product/${barcode}?fields=product_name,brands,ingredients_text,nutriments,image_url,allergens_tags,categories`;
    const response = await fetch(url);
    const data = await response.json();

    if (data.status === 0 || !data.product) {
      return null; // Product not found
    }

    const p = data.product;
    const nutriments = p.nutriments || {};

    return {
      productName: p.product_name || 'Unknown Product',
      brand: p.brands || 'Unknown Brand',
      ingredients: p.ingredients_text || 'Not available',
      imageUrl: p.image_url || null,
      categories: p.categories || '',
      allergens: (p.allergens_tags || []).map(a => a.replace('en:', '')),
      nutrition: {
        calories: nutriments['energy-kcal_100g'] || nutriments['energy-kcal'] || null,
        sugar: nutriments.sugars_100g || null,
        fat: nutriments.fat_100g || null,
        saturatedFat: nutriments['saturated-fat_100g'] || null,
        protein: nutriments.proteins_100g || null,
        sodium: nutriments.sodium_100g ? (nutriments.sodium_100g * 1000) : null, // convert g to mg
        fiber: nutriments.fiber_100g || null,
      },
    };
  } catch (error) {
    console.error('Open Food Facts API error:', error.message);
    return null;
  }
}

// ============================================
// Helper: Retry mechanism with exponential backoff
// ============================================
async function retryWithBackoff(fn, maxRetries = 3, baseDelay = 2000) {
  let lastError = null;
  
  for (let attempt = 1; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;
      
      // Don't retry on certain errors
      if (error.message.includes('authentication') || 
          error.message.includes('API key') ||
          error.message.includes('invalid') ||
          error.status === 400) {
        throw error;
      }
      
      // If this is the last attempt, throw the error
      if (attempt === maxRetries) {
        throw error;
      }
      
      // Calculate delay with exponential backoff
      const delay = baseDelay * Math.pow(2, attempt - 1);
      console.log(`⏳ Retry ${attempt}/${maxRetries} after ${delay}ms delay...`);
      
      // Wait before retry
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }
  
  throw lastError;
}

// ============================================
// Helper: Gemini Vision — Extract product info from image
// ============================================
async function extractProductFromImage(imageBuffer, mimeType) {
  // Updated model priority based on availability (May 2026)
  // gemini-1.5-flash is deprecated, using current models
  const visionModels = [
    'gemini-2.5-flash-lite',  // Budget-friendly, most reliable
    'gemini-2.0-flash',       // Stable fallback
    'gemini-2.5-flash'        // Latest but may have high demand
  ];

  const prompt = `You are a food product analysis expert. Analyze this product image and extract all visible information.

Return a JSON object with EXACTLY this structure (no markdown, no code fences, just raw JSON):
{
  "productName": "name of the product",
  "brand": "brand name or null",
  "ingredients": "comma-separated list of ingredients or null if not visible",
  "nutrition": {
    "calories": number or null,
    "sugar": number or null (in grams per 100g),
    "fat": number or null (in grams per 100g),
    "saturatedFat": number or null (in grams per 100g),
    "protein": number or null (in grams per 100g),
    "sodium": number or null (in mg per 100g),
    "fiber": number or null (in grams per 100g)
  },
  "allergens": ["list", "of", "allergens"] or [],
  "detectedText": "any other relevant text visible on the product label"
}

If you cannot identify the product or it's not a food item, return:
{ "error": "Could not identify food product in the image" }

IMPORTANT: Return ONLY valid JSON, no other text.`;

  // Convert image buffer to base64 for Gemini
  const imagePart = {
    inlineData: {
      data: imageBuffer.toString('base64'),
      mimeType: mimeType,
    },
  };

  let lastError = null;

  for (const modelName of visionModels) {
    try {
      console.log(`🔄 Trying vision model: ${modelName}`);
      
      // Use retry mechanism for each model
      const result = await retryWithBackoff(async () => {
        const model = genAI.getGenerativeModel({ model: modelName });
        return await model.generateContent([prompt, imagePart]);
      }, 3, 2000);
      
      const response = await result.response;
      let text = response.text().trim();

      // Clean up response — remove markdown code fences if present
      text = text.replace(/```json\n?/g, '').replace(/```\n?/g, '').trim();

      console.log(`✅ Vision model ${modelName} succeeded`);
      return JSON.parse(text);
    } catch (error) {
      console.error(`❌ Vision model ${modelName} failed:`, error.message);
      lastError = error;
      
      // Enhanced error handling for specific cases
      if (error.status === 503) {
        console.error(`🚫 Model ${modelName} is experiencing high demand (503)`);
        continue; // Try next model
      } else if (error.status === 429) {
        console.error(`🚫 Rate limit exceeded for model ${modelName} (429)`);
        continue; // Try next model
      } else if (error.message.includes('quota') || error.message.includes('rate limit') || error.message.includes('billing')) {
        throw new Error('API quota exceeded. Please check your Gemini API billing and try again later.');
      } else if (error.message.includes('not found') || error.message.includes('404')) {
        console.error(`Model ${modelName} not available, trying next...`);
        continue;
      } else if (error.message.includes('authentication') || error.message.includes('unauthorized') || error.message.includes('API key')) {
        throw new Error('Invalid API key. Please check your GEMINI_API_KEY in the .env file.');
      }
    }
  }

  // If all models fail, throw the last error
  throw new Error(`Failed to analyze image with Gemini Vision: ${lastError?.message || 'Unknown error'}`);
}

// ============================================
// Helper: Gemini — Health Analysis
// ============================================
async function analyzeHealth(productData, userProfile) {
  try {
    // Build nutrition string from available data
    const nutritionStr = productData.nutrition
      ? `Calories: ${productData.nutrition.calories ?? 'N/A'} kcal, Sugar: ${productData.nutrition.sugar ?? 'N/A'}g, Fat: ${productData.nutrition.fat ?? 'N/A'}g, Saturated Fat: ${productData.nutrition.saturatedFat ?? 'N/A'}g, Protein: ${productData.nutrition.protein ?? 'N/A'}g, Sodium: ${productData.nutrition.sodium ?? 'N/A'}mg, Fiber: ${productData.nutrition.fiber ?? 'N/A'}g`
      : 'Not available';

    const prompt = `You are a certified nutritionist AI. Analyze this food product specifically for a "${userProfile}" user.

PRODUCT DETAILS:
- Name: ${productData.productName || 'Unknown'}
- Brand: ${productData.brand || 'Unknown'}
- Ingredients: ${productData.ingredients || 'Not available'}
- Nutrition (per 100g): ${nutritionStr}
- Known allergens: ${(productData.allergens || []).join(', ') || 'None detected'}

USER PROFILE CONTEXT:
${getProfileContext(userProfile)}

Provide your analysis as a JSON object with EXACTLY this structure (no markdown, no code fences, just raw JSON):
{
  "verdict": "Safe to consume" or "Avoid" or "Consume in moderation",
  "reason": "2-3 line explanation of why this product is/isn't suitable for this user profile",
  "healthScore": number between 0 and 100,
  "allergyWarnings": ["specific allergens detected that are common concerns, e.g. peanut, gluten, dairy, soy, shellfish, eggs, tree nuts"],
  "healthierAlternatives": [
    { "name": "alternative product name", "reason": "why it's better" },
    { "name": "another alternative", "reason": "why it's better" }
  ]
}

IMPORTANT: Return ONLY valid JSON, no other text.`;

    // Use current models for health analysis (May 2026)
    const healthModels = [
      'gemini-2.5-flash-lite',  // Budget-friendly, most reliable
      'gemini-2.0-flash',       // Stable fallback
      'gemini-2.5-flash'        // Latest but may have high demand
    ];
    
    let lastError = null;
    
    for (const modelName of healthModels) {
      try {
        console.log(`🔄 Trying health model: ${modelName}`);
        
        const result = await retryWithBackoff(async () => {
          const model = genAI.getGenerativeModel({ model: modelName });
          return await model.generateContent(prompt);
        }, 3, 2000);
        
        const response = await result.response;
        let text = response.text().trim();

        // Clean up response — remove markdown code fences if present
        text = text.replace(/```json\n?/g, '').replace(/```\\n?/g, '').trim();

        console.log(`✅ Health model ${modelName} succeeded`);
        return JSON.parse(text);
      } catch (error) {
        console.error(`❌ Health model ${modelName} failed:`, error.message);
        lastError = error;
        
        // Enhanced error handling for specific cases
        if (error.status === 503) {
          console.error(`🚫 Model ${modelName} is experiencing high demand (503)`);
          continue; // Try next model
        } else if (error.status === 429) {
          console.error(`🚫 Rate limit exceeded for model ${modelName} (429)`);
          continue; // Try next model
        } else if (error.message.includes('quota') || error.message.includes('rate limit') || error.message.includes('billing')) {
          throw new Error('API quota exceeded. Please check your Gemini API billing and try again later.');
        } else if (error.message.includes('not found') || error.message.includes('404')) {
          console.error(`Model ${modelName} not available, trying next...`);
          continue;
        } else if (error.message.includes('authentication') || error.message.includes('unauthorized') || error.message.includes('API key')) {
          throw new Error('Invalid API key. Please check your GEMINI_API_KEY in the .env file.');
        }
      }
    }
    
    // If all models fail, throw the last error
    throw new Error(`Failed to analyze health with all models: ${lastError?.message || 'Unknown error'}`);
    
  } catch (error) {
    console.error('Gemini Health Analysis error:', error.message);
    throw error;
  }
}

// ============================================
// Helper: User profile context for Gemini prompt
// ============================================
function getProfileContext(profile) {
  const contexts = {
    diabetic: `This user is DIABETIC. Focus heavily on:
- Sugar content and glycemic impact
- Carbohydrate load
- Hidden sugars in ingredients (maltodextrin, dextrose, corn syrup, etc.)
- Flag anything with high sugar or refined carbs as dangerous`,

    fitness: `This user is focused on FITNESS. Focus on:
- Protein content (higher is better)
- Macro balance (protein, carbs, fats)
- Calorie density for energy
- Avoid ultra-processed ingredients
- Prefer whole food ingredients`,

    'weight-loss': `This user is focused on WEIGHT LOSS. Focus on:
- Total calorie count (lower is better)
- Fat content, especially saturated fat
- Hidden calories and serving size tricks
- Sugar content
- Fiber content (higher is better for satiety)`,

    general: `This is a GENERAL health-conscious user. Focus on:
- Overall nutritional balance
- Level of processing (whole foods vs ultra-processed)
- Additive and preservative content
- General vitamin and mineral content
- Balanced macro profile`,
  };

  return contexts[profile] || contexts.general;
}

// ============================================
// ROUTE: Serve Frontend (Root)
// ============================================
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'frontend', 'index.html'));
});

// ============================================
// ROUTE: Health Check
// ============================================
app.get('/api/health-check', (req, res) => {
  res.json({
    status: 'ok',
    message: 'Smart Grocery Scanner backend is running!',
    timestamp: new Date().toISOString(),
  });
});

// ============================================
// ROUTE: Scan Barcode — Lookup + Health Analysis
// ============================================
app.post('/api/scan', async (req, res) => {
  try {
    const { barcode, userProfile } = req.body;

    // Validate input
    if (!barcode) {
      return res.status(400).json({ error: 'Barcode is required' });
    }

    const profile = userProfile || 'general';
    console.log(`📦 Scanning barcode: ${barcode} for profile: ${profile}`);

    // Step 1: Fetch product from Open Food Facts
    const productData = await fetchOpenFoodFacts(barcode);

    if (!productData) {
      return res.status(404).json({
        error: 'Product not found',
        message: `No product found for barcode: ${barcode}. Try uploading an image of the product instead.`,
      });
    }

    console.log(`✅ Found product: ${productData.productName}`);

    // Step 2: Analyze health with Gemini
    const healthAnalysis = await analyzeHealth(productData, profile);

    console.log(`🏥 Health verdict: ${healthAnalysis.verdict}`);

    // Step 3: Return combined result
    res.json({
      success: true,
      source: 'barcode',
      product: productData,
      analysis: healthAnalysis,
    });
  } catch (error) {
    console.error('Scan error:', error.message);
    res.status(500).json({
      error: 'Analysis failed',
      message: error.message,
    });
  }
});

// ============================================
// ROUTE: Analyze Image — Vision + Health Analysis
// ============================================
app.post('/api/analyze-image', upload.single('image'), async (req, res) => {
  try {
    // Validate that an image was uploaded
    if (!req.file) {
      return res.status(400).json({ error: 'No image uploaded' });
    }

    const userProfile = req.body.userProfile || 'general';
    console.log(`🖼️ Analyzing image (${req.file.mimetype}, ${(req.file.size / 1024).toFixed(1)}KB) for profile: ${userProfile}`);

    // Step 1: Extract product info from image using Gemini Vision
    const productData = await extractProductFromImage(req.file.buffer, req.file.mimetype);

    if (productData.error) {
      return res.status(400).json({
        error: 'Could not identify product',
        message: productData.error,
      });
    }

    console.log(`✅ Extracted product: ${productData.productName}`);

    // Step 2: Analyze health with Gemini
    const healthAnalysis = await analyzeHealth(productData, userProfile);

    console.log(`🏥 Health verdict: ${healthAnalysis.verdict}`);

    // Step 3: Return combined result
    res.json({
      success: true,
      source: 'image',
      product: productData,
      analysis: healthAnalysis,
    });
  } catch (error) {
    console.error('Image analysis error:', error.message);
    res.status(500).json({
      error: 'Image analysis failed',
      message: error.message,
    });
  }
});

// ============================================
// Error handling middleware
// ============================================
app.use((err, req, res, next) => {
  // Handle multer errors (file too large, wrong type)
  if (err instanceof multer.MulterError) {
    if (err.code === 'LIMIT_FILE_SIZE') {
      return res.status(413).json({ error: 'File too large. Max size is 10MB.' });
    }
    return res.status(400).json({ error: err.message });
  }
  if (err) {
    return res.status(400).json({ error: err.message });
  }
  next();
});

// ============================================
// Health Check Endpoint
// ============================================
app.get('/api/health', (req, res) => {
  res.status(200).json({
    status: 'ok',
    timestamp: new Date().toISOString(),
    uptime: process.uptime(),
    port: PORT,
    environment: process.env.NODE_ENV || 'development',
    geminiApiConfigured: !!process.env.GEMINI_API_KEY
  });
});

// ============================================
// Frontend Route Handler
// ============================================
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'frontend', 'index.html'));
});

// ============================================
// Start the server
// ============================================
app.listen(PORT, () => {
  console.log('');
  console.log('🛒 ============================================');
  console.log('🛒  Smart Grocery Scanner — Backend Running');
  console.log(`🛒  Server:  http://localhost:${PORT}`);
  console.log(`🛒  API Key: ${process.env.GEMINI_API_KEY ? '✅ Loaded' : '❌ MISSING — Add to .env file'}`);
  console.log('🛒 ============================================');
  console.log('');
});
