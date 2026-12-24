# Fine-Tuned Model Error Analysis (Test Set)

- **Total evaluated:** 581
- **Total misclassified:** 371

## Most Common Confusions (True -> Predicted)

- `Returns and Exchanges` -> `Sales and Pre-Sales`: 18
- `Product Support` -> `Technical Support`: 18
- `Technical Support` -> `IT Support`: 15
- `IT Support` -> `Technical Support`: 15
- `Customer Service` -> `Sales and Pre-Sales`: 13
- `General Inquiry` -> `Sales and Pre-Sales`: 12
- `Product Support` -> `Sales and Pre-Sales`: 11
- `Customer Service` -> `IT Support`: 11
- `Human Resources` -> `Technical Support`: 10
- `Service Outages and Maintenance` -> `IT Support`: 10

## Sample Misclassified Examples (up to 15)

### Example 1
- **True label:** `Returns and Exchanges`
- **Predicted label:** `Product Support`
- **Raw output:** `{"category": "Product Support"}`
- **Ticket text:** Subject: Disruptions in investment optimization processes encountered  Faced interruptions; attempted to resolve by restarting and updating

### Example 2
- **True label:** `Customer Service`
- **Predicted label:** `Human Resources`
- **Raw output:** `{"category": "Human Resources"}`
- **Ticket text:** Subject: Information on Agile Team Structure  Dear Customer Support,\n\nI trust this message reaches you well. I am reaching out to request comprehensive details about the configuration of agile teams within the organization. Gaining insight into specific roles, duties, and workflows of these teams is essential for enhancing collaboration and streamlining project management. Could you kindly suppl...

### Example 3
- **True label:** `Billing and Payments`
- **Predicted label:** `Customer Service`
- **Raw output:** `{"category": "Customer Service"}`
- **Ticket text:** Subject: Exploring Data Analytics for Investment in Adobe Creative Cloud and Zoho Books  Could you provide more details on using data analytics for investment in Adobe Creative Cloud and Zoho Books? I need some guidance on integrating these tools.

### Example 4
- **True label:** `General Inquiry`
- **Predicted label:** `Returns and Exchanges`
- **Raw output:** `{"category": "Returns and Exchanges"}`
- **Ticket text:** Subject: Problem with Accessing Medical Records  Dear Customer Support,\n\nI am reporting a possible security concern within the hospital's system. The healthcare provider has encountered difficulties in retrieving medical information, potentially due to software conflicts or outdated security protocols. Despite efforts such as applying patch updates, performing system scans, and reviewing user pe...

### Example 5
- **True label:** `Human Resources`
- **Predicted label:** `Technical Support`
- **Raw output:** `{"category": "Technical Support"}`
- **Ticket text:** Subject: Software Performance Difficulties  Customer Support, users are experiencing performance problems with the software across various devices. These issues might be caused by resource-intensive applications or hardware compatibility concerns. Attempts to resolve by restarting devices and updating the software have not succeeded. We would appreciate your help in resolving this matter promptly....

### Example 6
- **True label:** `Customer Service`
- **Predicted label:** `Service Outages and Maintenance`
- **Raw output:** `{"category": "Service Outages and Maintenance"}`
- **Ticket text:** Subject: Support Request Problem  The project management SaaS has been experiencing sporadic outages impacting integrations. Recent updates to Signal Squarespace APIs might be the cause. Attempts to resolve included restarting services and clearing caches, but the issue persists.

### Example 7
- **True label:** `Human Resources`
- **Predicted label:** `Returns and Exchanges`
- **Raw output:** `{"category": "Returns and Exchanges"}`
- **Ticket text:** Subject: Security Measures for Medical Data on Handheld Scanners  I am contacting you to learn about the best security procedures for storing and transmitting medical data via our Handheld Scanners, which are crucial for protecting patient health information. Could you advise on encryption methods, such as AES, and authentication protocols, like two-factor authentication, that would be most suitab...

### Example 8
- **True label:** `Billing and Payments`
- **Predicted label:** `Returns and Exchanges`
- **Raw output:** `{"category": "Returns and Exchanges"}`
- **Ticket text:** Subject: Support for Investment Strategy Optimization  Could provide guidance on optimizing investment strategies using IBM Cloud data analytics tools to enhance returns?

### Example 9
- **True label:** `Technical Support`
- **Predicted label:** `Customer Service`
- **Raw output:** `{"category": "Customer Service"}`
- **Ticket text:** Subject: Support Request for ClickUp Integration  Hello Customer Support, I hope this message finds you well. I am facing an issue with the ClickUp integration which has led to delays in our projects. It seems like there might be a compatibility problem with the software. I have already attempted to restart our systems, check for any updates, and ensure all settings are correctly configured, but t...

### Example 10
- **True label:** `Technical Support`
- **Predicted label:** `Product Support`
- **Raw output:** `{"category": "Product Support"}`
- **Ticket text:** Subject: Problem with Forecasting Tool Today  Customer Support is preparing a report on the issue with the analytics tool for investment optimization. The tool is producing incorrect forecasts, which might be due to recent data integration issues. Steps already taken to resolve the issue, such as restarting the application and clearing cache, have not resolved the problem. We would greatly appreci...

### Example 11
- **True label:** `General Inquiry`
- **Predicted label:** `IT Support`
- **Raw output:** `{"category": "IT Support"}`
- **Ticket text:** Subject: Enhance Investment Data Analysis  Dear Customer Support, we are reaching out for assistance in optimizing our investment data analytics tools. We are considering integrating Microsoft Translator and ClickUp to enhance collaboration and insights. While our current tools are sufficient, we believe that the integration will help us better analyze and understand our investment data. We would ...

### Example 12
- **True label:** `Product Support`
- **Predicted label:** `Sales and Pre-Sales`
- **Raw output:** `{"category": "Sales and Pre-Sales"}`
- **Ticket text:** Subject: Incorporating SendGrid Project Management System  I am keen on integrating SendGrid into our project management SaaS platform. Could you provide more details on this? I would like to know the steps involved, potential benefits, and any limitations associated with the integration. Please let me know if there are any additional fees or requirements for the integration.

### Example 13
- **True label:** `Technical Support`
- **Predicted label:** `IT Support`
- **Raw output:** `{"category": "IT Support"}`
- **Ticket text:** Dear Customer Support, I am reporting a network connectivity issue that has disrupted access to our essential digital tools, which are crucial for our brand's growth strategies. The problem may have arisen from a recent firmware update on the Aruba 2530 switch. I have already tried rebooting the switch and verifying the connections, but the issue still persists. I would greatly appreciate it if yo...

### Example 14
- **True label:** `General Inquiry`
- **Predicted label:** `Sales and Pre-Sales`
- **Raw output:** `{"category": "Sales and Pre-Sales"}`
- **Ticket text:** Our digital marketing campaigns have plateaued. Despite efforts to refresh ad content and adjust targeting, the results have shown only minor improvements. We need assistance in pinpointing the underlying issues and in developing strategies to enhance engagement and drive conversions.

### Example 15
- **True label:** `Billing and Payments`
- **Predicted label:** `Returns and Exchanges`
- **Raw output:** `{"category": "Returns and Exchanges"}`
- **Ticket text:** Subject: Security Protocols for Medical Data Storage and Transmission  Dear Customer Support, I am contacting you to seek information on the security protocols recommended for storing and transmitting medical data. Given the sensitive nature of medical data, it is crucial to have strong protections in place to avoid unauthorized access or breaches. Could you please share the protocols used to ensu...
