import { NextRequest, NextResponse } from 'next/server';
import { readFile } from 'fs/promises';
import { extname } from 'path';

export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url);
    const filePath = searchParams.get('path');

    if (!filePath) {
      return NextResponse.json({ error: 'Path parameter is required' }, { status: 400 });
    }

    // Security check - ensure the path is within expected directories
    if (!filePath.includes('xai_plots') || !filePath.endsWith('.png')) {
      return NextResponse.json({ error: 'Invalid file path' }, { status: 403 });
    }

    try {
      const imageBuffer = await readFile(filePath);
      const ext = extname(filePath).toLowerCase();
      
      let contentType = 'image/png';
      if (ext === '.jpg' || ext === '.jpeg') {
        contentType = 'image/jpeg';
      } else if (ext === '.svg') {
        contentType = 'image/svg+xml';
      }

      return new NextResponse(new Uint8Array(imageBuffer), {
        headers: {
          'Content-Type': contentType,
          'Cache-Control': 'public, max-age=31536000', // Cache for 1 year
        },
      });
    } catch (fileError) {
      console.error('Error reading file:', fileError);
      return NextResponse.json({ error: 'File not found' }, { status: 404 });
    }
  } catch (error) {
    console.error('Error in XAI plot API:', error);
    return NextResponse.json({ error: 'Internal server error' }, { status: 500 });
  }
}