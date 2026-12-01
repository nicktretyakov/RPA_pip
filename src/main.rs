use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2;
use csv::WriterBuilder;
use headless_chrome::{Browser, LaunchOptions};
use hf_hub::{api::sync::Api, Repo, RepoType};
use nix::unistd::getpid;
use notify_rust::Notification;
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use sysinfo::System;
use tokenizers::Tokenizer;

// Структура данных, которую мы ожидаем получить от LLM и записать в CSV
#[derive(Debug, Serialize, Deserialize)]
struct ExtractedReport {
    source_url: Option<String>,
    domain_topic: String,
    summary_ru: String,
    action_required: bool,
}

// Шаг 1: Проверка ресурсов ОС перед запуском тяжелой нейросети
fn check_system_health() -> Result<()> {
    let mut sys = System::new_all()?;
    sys.refresh_memory();

    let free_ram_mb = sys.available_memory() / 1024 / 1024;
    let pid = getpid();

    println!(
        "[1. OS] PID: {} | Аптайм: {} сек | Доступно RAM: {} МБ",
        pid,
        System::uptime()?,
        free_ram_mb
    );

    if free_ram_mb < 2500 {
        println!("[1. OS] Внимание: мало свободной RAM для LLM (рекомендуется > 2.5 ГБ)");
    }
    Ok(())
}

// Шаг 2: Парсинг текста с веб-страницы через Headless Chrome
async fn scrape_webpage(url: &str) -> Result<String> {
    let target_url = url.to_string();
    println!("[2. Web] Открываем страницу: {}", target_url);

    tokio::task::spawn_blocking(move || -> Result<String> {
        let browser = Browser::new(LaunchOptions::default())
            .context("Не удалось запустить Chrome/Chromium")?;
        let tab = browser.new_tab()?;
        tab.navigate_to(&target_url)?;
        tab.wait_until_navigated()?;

        let title = tab.get_title().unwrap_or_default();
        // Извлекаем видимый текст со страницы через JS
        let body_text = tab
            .evaluate("document.body.innerText", false)?
            .value
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default();

        // Ограничиваем длину текста для экономии контекста LLM
        let clean_text: String = body_text.chars().take(1000).collect();
        let combined = format!("Заголовок: {}\nТекст страницы:\n{}", title, clean_text);

        println!("[2. Web] Спарсено символов: {}", combined.len());
        Ok(combined)
    })
    .await?
}

// Шаг 3: Анализ спарсенного текста локальной LLM (Qwen2.5-3B-Instruct GGUF)
fn extract_data_with_llm(raw_text: &str) -> Result<ExtractedReport> {
    println!("[3. LLM] Загрузка модели Qwen2.5-3B (при первом запуске скачается ~2 ГБ)...");
    let device = Device::Cpu;

    let api = Api::new()?;
    let tokenizer_repo = api.repo(Repo::new(
        "Qwen/Qwen2.5-3B-Instruct".to_string(),
        RepoType::Model,
    ));
    let tokenizer_path = tokenizer_repo.get("tokenizer.json")?;
    let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;

    let gguf_repo = api.repo(Repo::new(
        "Qwen/Qwen2.5-3B-Instruct-GGUF".to_string(),
        RepoType::Model,
    ));
    let model_path = gguf_repo.get("qwen2.5-3b-instruct-q4_k_m.gguf")?;

    let mut file = std::fs::File::open(&model_path)?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut model = Qwen2::from_gguf(content, &mut file, &device)?;

    // Промпт со строгой схемой JSON
    let prompt = format!(
        "<|im_start|>system\nТы RPA-аналитик. Проанализируй текст веб-страницы и верни ответ СТРОГО в виде валидного JSON без markdown-разметки со следующими полями:\n\
        {{\"domain_topic\": \"тема сайта на русском\", \"summary_ru\": \"краткое описание в 1 предложение на русском\", \"action_required\": false}}<|im_end|>\n\
        <|im_start|>user\n{}<|im_end|>\n\
        <|im_start|>assistant\n",
        raw_text
    );

    let tokens = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    let mut all_tokens = tokens.get_ids().to_vec();
    let eos_token = tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);

    let mut logits_processor = LogitsProcessor::new(42, Some(0.1), None);
    let mut generated_text = String::new();

    println!("[3. LLM] Генерация JSON-отчета:");
    let input = Tensor::new(all_tokens.as_slice(), &device)?.unsqueeze(0)?;
    let logits = model.forward(&input, 0)?.squeeze(0)?;
    let mut next_token = logits_processor.sample(&logits)?;
    all_tokens.push(next_token);

    if let Ok(text) = tokenizer.decode(&[next_token], true) {
        generated_text.push_str(&text);
        print!("{}", text);
    }

    for _ in 0..256 {
        if next_token == eos_token {
            break;
        }
        let input = Tensor::new(&[next_token], &device)?.unsqueeze(0)?;
        let pos = all_tokens.len() - 1;
        let logits = model.forward(&input, pos)?.squeeze(0)?;

        next_token = logits_processor.sample(&logits)?;
        all_tokens.push(next_token);

        if let Ok(text) = tokenizer.decode(&[next_token], true) {
            generated_text.push_str(&text);
            print!("{}", text);
            std::io::stdout().flush()?;
        }
    }
    println!();

    // Очищаем ответ от возможных markdown-блоков ```json ... ```
    let clean_json = generated_text
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let report: ExtractedReport = serde_json::from_str(clean_json)
        .with_context(|| format!("Не удалось распарсить JSON от LLM: {}", clean_json))?;

    Ok(report)
}

// Шаг 4: Дозапись структурированного результата в CSV-файл
fn save_to_csv(file_path: &str, report: &ExtractedReport) -> Result<()> {
    let file_exists = Path::new(file_path).exists();

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(file_path)?;

    // Пишем заголовки колонок только если файл создается впервые
    let mut wtr = WriterBuilder::new()
        .has_headers(!file_exists)
        .from_writer(file);

    wtr.serialize(report)?;
    wtr.flush()?;

    println!("[4. CSV] Запись успешно добавлена в файл: {}", file_path);
    Ok(())
}

// Шаг 5: Системное уведомление на рабочий стол Linux
fn send_desktop_notification(summary: &str) {
    if let Err(e) = Notification::new()
        .summary("Rust RPA: Задача выполнена")
        .body(summary)
        .show()
    {
        eprintln!("[5. OS] Не удалось показать уведомление (нет GUI-сессии): {}", e);
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    println!("=== Запуск автономного RPA-конвейера на Rust ===");

    let target_url = "https://example.com";
    let report_file = "rpa_report.csv";

    // 1. Проверяем состояние системы
    check_system_health()?;

    // 2. Парсим данные с сайта
    let page_text = scrape_webpage(target_url).await?;

    // 3. Обрабатываем текст через локальную LLM в отдельном потоке (чтобы не блокировать Tokio)
    let mut report = tokio::task::spawn_blocking(move || extract_data_with_llm(&page_text)).await??;
    report.source_url = Some(target_url.to_string());

    // 4. Сохраняем результат в CSV
    save_to_csv(report_file, &report)?;

    // 5. Уведомляем пользователя
    let status_msg = format!(
        "Сайт {} обработан. Тема: {}",
        target_url, report.domain_topic
    );
    send_desktop_notification(&status_msg);

    println!("=== Конвейер успешно завершен ===");
    Ok(())
}
