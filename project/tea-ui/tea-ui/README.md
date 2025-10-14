# TEA Biomarker UI - Interface Web Interativa

## 📋 Visão Geral

Interface web moderna em React/Next.js para o sistema TEA Biomarker, permitindo classificação automática de imagens para detecção de Transtorno do Espectro Autista (TEA) através de uma interface intuitiva e amigável.

## 🎯 Características Principais

### 🖼️ Upload Inteligente
- **Drag & Drop**: Arraste imagens diretamente para a interface
- **Validação Automática**: Verificação de formato e tamanho
- **Preview Imediato**: Visualização da imagem antes do processamento
- **Suporte Múltiplos Formatos**: JPG, PNG, JPEG (máx. 10MB)

### ⚡ Pipeline em Tempo Real
- **4 Etapas Visualizadas**:
  1. ✅ Validação da Imagem
  2. 🔬 Extração de Features (1074 dimensões)
  3. 🤖 Classificação (SimpleHybridTEAClassifier)
  4. 📊 Análise XAI (Explicabilidade)

### 📊 Resultados Detalhados
- **Predição Clara**: TEA DETECTADO / TEA NÃO DETECTADO
- **Nível de Confiança**: Percentual de certeza do modelo
- **Distribuição de Probabilidades**: Barras animadas
- **Top Features**: 15 características mais importantes
- **Análise por Modalidade**: AUs, Microexpressões, Embeddings, Fuzzy

## 🚀 Como Usar

### 1. Iniciar a Interface
```bash
npm run dev
```
Acesse: http://localhost:3000

### 2. Classificar uma Imagem
1. **Upload**: Arraste uma imagem ou clique para selecionar
2. **Aguarde**: Acompanhe o progresso pelas 4 etapas
3. **Resultados**: Visualize a classificação e análise XAI
4. **Nova Análise**: Clique em "Nova Classificação"

### 3. Interpretar Resultados

#### Predição Principal
- 🔴 **TEA DETECTADO**: Probabilidade > 50% para autismo
- 🟢 **TEA NÃO DETECTADO**: Probabilidade < 50% para autismo

#### Nível de Confiança
- 🟢 **≥80%**: Alta confiança
- 🟡 **60-79%**: Confiança moderada  
- 🔴 **<60%**: Baixa confiança

## 🏗️ Arquitetura Técnica

### Frontend (React/Next.js)
```
src/
├── app/
│   ├── page.tsx              # Página principal
│   └── api/
│       └── process-step/     # API endpoints
├── components/
│   ├── Header.tsx            # Cabeçalho
│   ├── ImageUpload.tsx       # Upload drag & drop
│   ├── ProcessingStatus.tsx  # Status do pipeline
│   └── ClassificationResults.tsx # Resultados
└── types/
    └── index.ts              # Tipos TypeScript
```

### Comandos de Desenvolvimento
```bash
npm run dev      # Servidor desenvolvimento (http://localhost:3000)
npm run build    # Build produção
npm run start    # Servidor produção
npm run lint     # Verificar código
```

---

**TEA Biomarker UI v1.0.0** - Sistema de classificação automática para TEA com interface web moderna.
